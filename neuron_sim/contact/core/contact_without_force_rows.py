# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups.
"""Read contact-frame wrenches without filtering out detected, rowless slots."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.forces import contact_force_row_ranges as _contact_force_row_ranges
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.fixed_slot_body_contact_force import execute_ops as execute_ops
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="contact_without_force_rows",
    summary="Read contact-frame wrenches without filtering out detected, rowless slots.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('contact_without_force_rows',
                  ('contact_cand', 'efc_address', 'contact_dim', 'contact_friction', 'efc_force'),
                  ('geometry_valid', 'row_index', 'row_valid', 'contact_force'))


def emit(cx, candidate, address, dim, friction, force, cone):
    """Borrow fixed slots and C-order rows; return four owned tiles in BINDING order.

    Geometry stays resident, unchanged. Occupied slots have either a negative
    address or a complete interval in force. row_valid[:,0] is the slot's
    force-valid bit; unused row indices are -1, not addresses in force.
    """
    slots = candidate.shape[0]
    if friction.shape != (slots, 5) or force.shape[1] != 1 or any(
            cx.dtypes[tile.slot] != nl.float32 for tile in (friction, force)):
        raise ValueError('expected float32 friction[S,5] and force[R,1]')
    geometry = cx.temp(slots, 1, nl.int32)
    cx.issue('ge', geometry, candidate, 0)
    index, valid = _contact_force_row_ranges.emit(cx, candidate, address, dim, cone)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    rows = force.shape[0]
    table = cx.temp(rows + 1, 1)
    cx.issue('fill', table.rows(0, 1), table.rows(0, 1), 0.)
    if rows:
        cx.issue('copy', table.rows(1, rows), force)
    raw = cx.temp(*index.shape)
    cx.ops.append(('contact_gather', raw.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(safe)
    cx.release(table)
    if cone == ConeType.ELLIPTIC:
        return geometry, index, valid, raw

    local = cx.temp(slots, 6)
    cx.issue('fill', local, local, 0.)
    cx.issue('sum_cols', local.cols(0), raw)
    for pair in range(5):
        diff = cx.binary('sub', raw.cols(2 * pair), raw.cols(2 * pair + 1))
        cx.issue('mul', diff, diff, friction.cols(pair))
        cx.issue('copy_if', local.cols(pair + 1), diff, valid.cols(2 * pair + 1))
        cx.release(diff)
    cx.release(raw)
    return geometry, index, valid, local


def _build(model, group):
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    cx = _conv.Context(group)
    inputs = [cx.temp(count, 1, nl.int32) for _ in range(3)]
    inputs.extend((cx.temp(count, 5), cx.temp(layout.nefc_max, 1)))
    dests = tuple(tile.slot for tile in emit(cx, *inputs, model.opt.cone))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(candidate, address, dim, friction, force):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, source in enumerate((candidate, address, dim, friction, force)):
            nisa.dma_copy(dst=tiles[num], src=source)
        execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[dest], dtypes[dest], buffer=nl.shared_hbm) for dest in dests)
        for num, dest in enumerate(dests):
            nisa.dma_copy(dst=outputs[num], src=tiles[dest])
        return outputs

    cx.instructions['DMA'] += len(inputs) + len(dests)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:len(inputs)], (np.int32,) * 3 + (np.float32,) * 2)


def build(m, G=1):
    """Standalone batch wrapper for private ports, not a public exchange segment."""
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
