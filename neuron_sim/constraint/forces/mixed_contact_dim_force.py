# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched fixed-slot spans; mask compact rows before J transpose.
"""Contact-only generalized force from current slot metadata and compact assembled rows."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.contact.slots import contact_row_owner as _contact_row_owner
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="mixed_contact_dim_force",
    summary="Contact-only generalized constraint force from slot dimensions and compact assembled rows.",
    reference=(),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('mixed_contact_dim_force', ('contact_cand', 'contact_dim', 'efc_address', 'efc_J', 'efc_force'),
                  ('efc_id', 'efc_active', 'qfrc_constraint'))


def emit(cx, cone, candidate, dim, address, jacobian, force):
    """Borrow slot columns and disjoint compact rows; return contact owners, mask and J.T @ f."""
    if dim.shape != candidate.shape or dim.shape != address.shape or force.shape != (jacobian.shape[0], 1):
        raise ValueError('expected matching slot columns and one multiplier per Jacobian row')
    slots, live, width, stop = (cx.temp(*dim.shape, nl.int32) for _ in range(4))
    cx.ops.append(('owner_iota', slots.slot, None, None))
    cx.instructions['GpSimd'] += 1
    cx.issue('copy', width, dim)
    if ConeType(cone) == ConeType.PYRAMIDAL:
        cx.issue('ge', live, dim, 2)
        cx.issue('offset', stop, dim, -1)
        cx.issue('scale', stop, stop, 2)
        cx.issue('copy_if', width, stop, live)
    cx.issue('ge', live, candidate, 0)
    cx.issue('ge', stop, address, 0)
    cx.issue('mul', live, live, stop)
    cx.issue('mul', width, width, live)
    cx.ops.append(('compact_add_int32', stop.ref(), address.ref(), width.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(width)
    cx.release(live)
    owners, active = _contact_row_owner.emit(cx, slots, address, stop, force.shape[0])
    cx.release(stop)
    cx.release(slots)
    masked = cx.select(active, force, 0.)
    result = _matvec.emit_jtf(cx, jacobian, masked)
    cx.release(masked)
    return owners, active, result


def execute_ops(tiles, ops):
    for instruction in ops:
        if instruction[0] == 'compact_add_int32':
            _contact_compact.execute_ops(tiles, (instruction,))
        else:
            _matvec.execute_ops(tiles, (instruction,), _contact_row_owner.execute_ops)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    count = make_contact_layout(model).ncon_max
    rows = make_constraint_layout(model).nefc_max
    if not count or not rows or not model.nv:
        raise ValueError('expected contact storage and at least one DOF')
    cx = _conv.Context(group)
    inputs = [cx.temp(count, 1, nl.int32) for _ in range(3)]
    inputs.extend((cx.temp(rows, model.nv), cx.temp(rows, 1)))
    outputs = tuple(tile.slot for tile in emit(cx, model.opt.cone, *inputs))
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(candidate, dim, address, jacobian, force):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((candidate, dim, address, jacobian, force)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=tiles[index])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], (np.int32,) * 3 + (np.float32,) * 2)
