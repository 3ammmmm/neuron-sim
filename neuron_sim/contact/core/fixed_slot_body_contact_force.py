# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups. Decode runtime slot dimensions in SBUF.
"""Contact-only body wrenches from same-frame solver rows in a caller's Context."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core import contact_body_wrench as _contact_body_wrench
from neuron_sim.constraint.forces import contact_force_row_ranges as _contact_force_row_ranges
from neuron_sim.contact.slots import contact_sensor_gather as _contact_sensor_gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, ConeType

OPERATOR = Operator(
    name="fixed_slot_body_contact_force",
    summary="Decode fixed-slot contact forces from the solver rows and accumulate them into body wrenches.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_fixed_slot_body_contact_force', ('subtree_com', 'contact_cand', 'efc_address', 'contact_dim',
                  'efc_force', 'contact_friction', 'contact_frame', 'contact_pos', 'contact_geom'), ('cfrc_ext',))


def execute_ops(slots, ops):
    _contact_sensor_gather.execute_ops(slots, ops, lower=_contact_force_row_ranges.execute_ops)


def emit(cx, model, subtree_com, candidate, address, dim, force, friction, frame, pos, geom):
    """Borrow slot-aligned fields and the uncut force column; return owned torque:force rows.

    Occupied, nonnegative addresses must describe intervals within force. Empty
    slots and negative addresses have no effect even if their geometry is stale.
    """
    layout = make_constraint_layout(model)
    if not any(dest >= 0 for dest in layout.contact_efc_address):
        result = cx.temp(model.nbody, 6)
        cx.issue('fill', result, result, 0.)
        return result
    index, valid = _contact_force_row_ranges.emit(cx, candidate, address, dim, model.opt.cone)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    cx.release(index)
    rows = force.shape[0]
    table = cx.temp(rows + 1, 1)
    cx.issue('fill', table.rows(0, 1), table.rows(0, 1), 0.)
    if rows:
        cx.issue('copy', table.rows(1, rows), force)
    raw = cx.temp(*safe.shape)
    cx.ops.append(('contact_gather', raw.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(safe)
    cx.release(table)
    if model.opt.cone == ConeType.PYRAMIDAL:
        slots = raw.shape[0]
        local = cx.temp(slots, 6)
        cx.issue('fill', local, local, 0.)
        cx.issue('sum_cols', local.cols(0), raw)
        for pair in range(5):
            diff = cx.binary('sub', raw.cols(2 * pair), raw.cols(2 * pair + 1))
            cx.issue('mul', diff, diff, friction.cols(pair))
            cx.issue('copy_if', local.cols(pair + 1), diff, valid.cols(2 * pair + 1))
            cx.release(diff)
        cx.release(raw)
    else:
        local = raw
    active = cx.temp(layout.nefc_max, 1, nl.int32)
    cx.issue('fill', active, active, 0)
    for slot, dest in enumerate(layout.contact_efc_address):
        if dest >= 0:
            cx.issue('copy', active.rows(int(dest), 1), valid.rows(slot, 1).cols(0))
    cx.release(valid)
    result = _contact_body_wrench.emit(cx, model, local, frame, pos, geom, candidate, active, subtree_com)
    cx.release(active)
    cx.release(local)
    return result


def build(model, G=1):
    """Standalone private tensor ports; fused callers can use emit and execute_ops."""
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    sizes = [(model.nbody, 3), (count, 1), (count, 1), (count, 1), (layout.nefc_max, 1),
             (count, 5), (count, 9), (count, 3), (count, 2)]
    reads = BINDING.reads if any(dest >= 0 for dest in layout.contact_efc_address) else BINDING.reads[:1]
    integer = {'contact_cand', 'efc_address', 'contact_dim', 'contact_geom'}
    cx = _conv.Context(G)
    ports = len(reads)
    inputs = [cx.temp(*size, nl.int32 if name in integer else nl.float32)
              for name, size in zip(reads, sizes[:ports], strict=True)]
    dest = emit(cx, model, *inputs, *([None] * (len(sizes) - ports))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(com, cand=None, addr=None, dim=None, force=None, friction=None, frame=None, pos=None, geom=None):
        sources = (com, cand, addr, dim, force, friction, frame, pos, geom)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=tiles[index], src=sources[index])
        execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dest])
        return output

    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if name in integer else np.float32 for name in reads))
