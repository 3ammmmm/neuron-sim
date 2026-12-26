# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot writes; resident per-lane row routing.
"""Write fixed-slot pyramidal pairs at their same-frame constraint addresses."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.constraint.forces import contact_force_row_ranges as ranges
from neuron_sim.runtime import conv as _conv
from neuron_sim.constraint.contact_rows.pyramid_row_pair import kernel as _pyramid_row_pair
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="pyramid_slot_row_ranges",
    summary="Write fixed-slot pyramidal pairs at their same-frame constraint addresses.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('pyramid_slot_row_ranges', ('contact_dim', 'efc_address', 'axis_jac', 'contact_friction', 'efc_J'),
                  ('efc_J',))


def emit(cx, contact_dim, efc_address, axis_jac, contact_friction, efc_J):
    """Borrow slot columns and row-major [R*nv,1] initial rows; return an owned tile."""
    slots, columns = contact_dim.shape
    axes, rem = divmod(contact_friction.shape[0], slots) if slots else (0, 0)
    nv = axis_jac.shape[0] // (slots * (axes + 1)) if slots else 0
    rows = efc_J.shape[0] // nv if nv else 0
    if (columns != 1 or rem or axes > 5 or contact_friction.shape[1] != 1 or
            axis_jac.shape != (slots * (axes + 1) * nv, 1) or efc_address.shape != contact_dim.shape or
            efc_J.shape[1] != 1 or (slots and efc_J.shape[0] != rows * nv)):
        raise ValueError('expected matching fixed-slot dimensions, addresses, axes and coefficients')
    dest = cx.temp(*efc_J.shape)
    if not dest.shape[0]:
        return dest
    cx.issue('copy', dest, efc_J)
    if not axes:
        return dest
    candidate = cx.temp(slots, 1, nl.int32)
    cx.issue('offset', candidate, contact_dim, -2)
    indices, valid = ranges.emit(cx, candidate, efc_address, contact_dim, ConeType.PYRAMIDAL)
    cx.release(valid)
    cx.release(candidate)
    grid = cx.temp(rows, 1, nl.int32)
    match = cx.temp(rows, 1, nl.uint32)
    cx.ops.append(('row_grid', grid.ref(), None, None))
    cx.instructions['GpSimd'] += 1
    for slot in range(slots):
        base = slot * (axes + 1) * nv
        pairs = _pyramid_row_pair.emit(cx, axis_jac.rows(base, nv), axis_jac.rows(base + nv, axes * nv),
                                       contact_friction.rows(slot * axes, axes))
        for offset in range(2 * axes):
            index = indices.rows(slot, 1).cols(offset)
            cx.ops.append(('row_match', match.ref(), grid.ref(), index.ref()))
            cx.ops.append(('write_row', dest.ref(), pairs.rows(offset * nv, nv).ref(), match.ref()))
            cx.instructions['Vector'] += 2
        cx.release(pairs)
    for tile in (match, grid, indices):
        cx.release(tile)
    return dest


def execute_ops(tiles, ops):
    for op, dst, left, right in ops:
        target = _conv._view(tiles, dst)
        groups, rows = target.shape[1:3]
        if op == 'row_grid':
            nisa.iota(dst=target, pattern=[[0, groups], [1, rows], [0, 1]])
        elif op == 'row_match':
            index = _conv._view(tiles, right).broadcast(2, rows)
            nisa.tensor_tensor(dst=target, data1=_conv._view(tiles, left), data2=index, op=nl.equal,
                               engine=nisa.vector_engine)
        elif op == 'write_row':
            rows, width = right[2] - right[1], left[2] - left[1]
            target = tiles[dst[0]].reshape((128, groups, rows, width))
            source = tiles[left[0]]
            stride = source.shape[2] * source.shape[3]
            values = source.ap(pattern=((groups * stride, 128), (stride, groups), (0, rows), (1, width)),
                               offset=left[1])
            nisa.tensor_copy_predicated(dst=target, src=values, predicate=_conv._view(tiles, right).broadcast(3, width))
        else:
            ranges.execute_ops(tiles, ((op, dst, left, right),))


def build(slots, axes, nv, rows, G=1):
    """Private physical-batch wrapper; axes counts non-normal directions per slot."""
    cx = _conv.Context(G)
    sizes = ((slots, 1, nl.int32), (slots, 1, nl.int32), (slots * (axes + 1) * nv, 1), (slots * axes, 1),
             (rows * nv, 1))
    inputs = tuple(cx.temp(*size) for size in sizes)
    dest = emit(cx, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(contact_dim, efc_address, axis_jac, contact_friction, efc_J):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, source in enumerate((contact_dim, efc_address, axis_jac, contact_friction, efc_J)):
            nisa.dma_copy(dst=tiles[idx], src=source)
        execute_ops(tiles, ops)
        result = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[dest])
        return (result,)

    cx.instructions['DMA'] += len(inputs) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.int32, np.int32, np.float32, np.float32, np.float32))
