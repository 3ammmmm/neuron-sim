"""Resident per-environment matvecs. Lower the caller's stream with execute_ops.

J has free axes (row,dof); vectors are columns. A strided J.T view costs
no storage. When W leaves room for a second J, build keeps a contiguous J.T
for reuse by both transpose products. Neither path transposes environments.
Arguments are borrowed; each emitter returns a caller-owned whole tile.
"""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout_constraint
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="matvec",
    summary="Per-environment Jacobian, transpose-Jacobian and sparse inertia matrix-vector products.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit_transpose", "emit_jv", "emit_jtf", "emit_weighted_jtf",
            "emit_mp", "Workspace"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_matvec', ('efc_J', 'p', 'f', 'efc_D', 'efc_active', 'M'),
                  ('jv', 'jtf', 'weighted_jtf', 'mp'))


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op in ('mv_rows', 'mv_cols', 'mv_transpose'):
            result = _conv._view(slots, dest)
            matrix = _conv._view(slots, left)
            if op != 'mv_rows':
                matrix = matrix.permute((0, 1, 3, 2))
            if op == 'mv_transpose':
                nisa.tensor_copy(dst=result, src=matrix, engine=nisa.vector_engine)
            else:
                vector = _conv._view(slots, right).permute((0, 1, 3, 2)).broadcast(2, matrix.shape[2])
                nisa.tensor_tensor(dst=result, data1=matrix, data2=vector, op=nl.multiply,
                                   engine=nisa.vector_engine)
        else:
            lower(slots, ((op, dest, left, right),))


def _issue(cx, op, result, matrix, vector=None):
    cx.ops.append((op, result.ref(), matrix.ref(), None if vector is None else vector.ref()))
    cx.instructions['Vector'] += 1


def emit_transpose(cx, jacobian):
    rows, dofs = jacobian.shape
    result = cx.temp(dofs, rows)
    if rows and dofs:
        _issue(cx, 'mv_transpose', result, jacobian)
    return result


def _product(cx, matrix, vector, transpose):
    rows, width = matrix.shape[::-1] if transpose else matrix.shape
    if vector.shape != (width, 1):
        raise ValueError('matvec vector must be a matching column tile')
    result = cx.temp(rows, 1)
    if not rows or not width:
        if rows:
            cx.issue('fill', result, result, 0.)
        return result
    # ``reserve``: bytes a caller holds back so its slots still pack (``fused_step._build``).
    room = _conv.CAPACITY - getattr(cx, 'reserve', 0) - cx.live
    block = min(rows, max(1, room // (4 * cx.G * width)))
    products = cx.temp(block, width)
    for start in range(0, rows, block):
        count = min(block, rows - start)
        part = matrix.cols(start, count) if transpose else matrix.rows(start, count)
        scratch = products.rows(0, count)
        _issue(cx, 'mv_cols' if transpose else 'mv_rows', scratch, part, vector)
        cx.issue('sum_cols', result.rows(start, count), scratch)
    cx.release(products)
    return result


def emit_jv(cx, jacobian, vector):
    return _product(cx, jacobian, vector, False)


def emit_jtf(cx, jacobian, force, *, jt=None):
    return _product(cx, jacobian if jt is None else jt, force, jt is None)


def emit_weighted_jtf(cx, jacobian, force, diagonal, active, *, jt=None):
    if not force.shape[0]:
        return emit_jtf(cx, jacobian, force, jt=jt)
    scaled = cx.binary('mul', force, diagonal)
    weighted = cx.select(active, scaled, 0.)
    cx.release(scaled)
    result = emit_jtf(cx, jacobian, weighted, jt=jt)
    cx.release(weighted)
    return result


def emit_mp(cx, model, mass, vector):
    return _math.emit_mul_m(cx, model, mass, vector)


class Workspace(_conv.Context):
    """Track simultaneous uses across all lifetimes of each reusable slot.

    ``reserve`` bytes/partition are kept out of the room that capacity-sized scratch (the matvec product
    blocks) may take, so that the packed placement (``allocation``), which can exceed the live peak, still
    fits.
    """

    def __init__(self, group, reserve=0):
        super().__init__(group)
        self.reserve = int(reserve)
        self.conflicts = []
        self.retired = set()

    def end_phase(self):
        """Give later temporaries independent placement even for matching shapes."""
        self.retired.update(self.free)
        self.free.clear()

    def temp(self, rows, width, dtype=nl.float32):
        tile = super().temp(rows, width, dtype)
        if tile.slot == len(self.conflicts):
            self.conflicts.append(set())
        for other in range(len(self.shapes)):
            if other != tile.slot and other not in self.free and other not in self.retired:
                self.conflicts[tile.slot].add(other)
                self.conflicts[other].add(tile.slot)
        return tile

    def allocation(self, *, compact=False):
        if not compact and self.slot_bytes <= _conv.CAPACITY:
            return self.slot_bytes, None
        sizes = [prod(shape[1:]) * np.dtype(dtype).itemsize
                 for shape, dtype in zip(self.shapes, self.dtypes, strict=True)]
        offsets = {}
        for slot in sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True):
            start = 0
            for other in sorted(self.conflicts[slot] & offsets.keys(), key=offsets.__getitem__):
                if start + sizes[slot] <= offsets[other]:
                    break
                start = max(start, offsets[other] + sizes[other])
            offsets[slot] = start
        end = max(offsets[slot] + size for slot, size in enumerate(sizes))
        return end, tuple(offsets[slot] for slot in range(len(sizes)))


def build(m, G=1, *, cache_transpose=None):
    return m.cache((__name__, G, cache_transpose), lambda: _build(m, G, cache_transpose))


def _build(model, group, cache_transpose):
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    dofs = model.nv
    working = layout_constraint.sbuf_bytes(model, group)
    with_copy = working + 4 * group * rows * dofs
    use_copy = with_copy <= _conv.CAPACITY if cache_transpose is None else cache_transpose
    required = with_copy if use_copy else working
    if required > _conv.CAPACITY:
        raise _conv.CapacityError(f'nv={dofs}, nefc_max={rows}, G={group}, W={working}, required={required}, '
                                  f'available={_conv.CAPACITY}; reduce max_contact_points')
    cx = Workspace(group)
    jacobian = cx.temp(rows, dofs)
    vector = cx.temp(dofs, 1)
    force = cx.temp(rows, 1)
    diagonal = cx.temp(rows, 1)
    active = cx.temp(rows, 1, nl.int32)
    mass = cx.temp(len(model.M_colind), 1)
    forward = emit_jv(cx, jacobian, vector)
    transpose = emit_transpose(cx, jacobian) if use_copy else None
    reverse = emit_jtf(cx, jacobian, force, jt=transpose)
    masked = emit_weighted_jtf(cx, jacobian, force, diagonal, active, jt=transpose)
    if transpose is not None:
        cx.release(transpose)
    cx.end_phase()
    inertia = emit_mp(cx, model, mass, vector)
    outputs = tuple(tile.slot for tile in (forward, reverse, masked, inertia) if tile.shape[0])
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    peak, offsets = cx.allocation(compact=True)
    spans = tuple((offset // 4, offset // 4 + group * shape[2] * shape[3])
                  for offset, shape in zip(offsets, shapes, strict=True))
    if peak > _conv.CAPACITY:
        raise _conv.CapacityError(f'{peak} bytes/partition exceeds {_conv.CAPACITY}')
    sources = tuple(range(6)) if rows else (vector.slot, mass.slot)
    cx.instructions['DMA'] += len(sources) + len(outputs)

    def lower(inputs):
        assert max(required, peak) <= nl.tile_size.sbuf_fmax_bytes
        storage = nl.ndarray((128, peak // 4), dtype=nl.float32, buffer=nl.sbuf)
        slots = [storage[:, start:stop].reshape(shapes[index]).view(types[index]) if stop > start else None
                 for index, (start, stop) in enumerate(spans)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[source], src=inputs[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    if rows:
        @nki.jit
        def kernel(jac, direction, forces, weights, mask, inertia_entries):
            return lower((jac, direction, forces, weights, mask, inertia_entries))
    else:
        @nki.jit
        def kernel(direction, inertia_entries):
            return lower((direction, inertia_entries))

    dtypes = (np.float32,) * 4 + (np.int32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        peak, kernel, tuple(shapes[index] for index in sources),
                        tuple(dtypes[index] for index in sources), tuple(BINDING.reads[index] for index in sources),
                        BINDING.writes if rows else BINDING.writes[1:])
