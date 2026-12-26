# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support.py (MuJoCo 4.1.0).
# Changes: batched NumPy, static condim groups; return contact-frame rows.
"""Decode the first solved frame without transforming or combining contacts."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.forces import contact_force_row_ranges as _contact_force_row_ranges
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.core.fixed_slot_body_contact_force import execute_ops
from neuron_sim.types import Binding, ConeType
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="first_contact_wrench",
    summary="Decode the contact-frame wrench of each contact slot from the solved constraint rows.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('gate_first_contact_wrench', ('contact_cand', 'contact_geom', 'contact_dim', 'efc_address',
                  'contact_friction', 'efc_force'), ('contact_force',))


def emit(cx, cone, candidate, geom, dim, address, friction, force):
    """Borrow same-frame tiles; active rigid pairs supply in-bounds spans, inactive addresses are -1."""
    slots = candidate.shape[0]
    pair = cx.temp(slots, 2, nl.int32)
    cx.issue('ge', pair, geom, 0)
    live = cx.temp(slots, 1, nl.int32)
    cx.issue('mul', live, pair.cols(0), pair.cols(1))
    cx.release(pair)
    start = cx.temp(slots, 1, nl.int32)
    cx.issue('fill', start, start, -1)
    cx.issue('copy_if', start, address, live)
    cx.release(live)
    index, valid = _contact_force_row_ranges.emit(cx, candidate, start, dim, cone)
    cx.release(start)
    safe = cx.temp(*index.shape, nl.uint32)
    cx.issue('offset', safe, index, 1)
    cx.release(index)
    rows = force.shape[0]
    table = cx.temp(rows + 1, 1)
    cx.issue('fill', table.rows(0, 1), table.rows(0, 1), 0.)
    cx.issue('copy', table.rows(1, rows), force)
    raw = cx.temp(*safe.shape)
    cx.ops.append(('contact_gather', raw.ref(), table.ref(), safe.ref()))
    cx.instructions['GpSimd'] += cx.G
    cx.release(safe)
    cx.release(table)
    if cone == ConeType.ELLIPTIC:
        cx.release(valid)
        return raw

    local = cx.temp(slots, 6)
    cx.issue('fill', local, local, 0.)
    cx.issue('sum_cols', local.cols(0), raw)
    for pair_index in range(5):
        offset = 2 * pair_index
        diff = cx.binary('sub', raw.cols(offset), raw.cols(offset + 1))
        cx.issue('mul', diff, diff, friction.cols(pair_index))
        cx.issue('copy_if', local.cols(pair_index + 1), diff, valid.cols(offset + 1))
        cx.release(diff)
    cx.release(raw)
    cx.release(valid)
    return local


def build(model, G=1):
    """Build a private physical batch with explicit runtime row addresses."""
    layout = make_constraint_layout(model)
    slots = len(layout.contact_efc_address)
    cx = _conv.Context(G)
    inputs = [cx.temp(slots, width, nl.int32) for width in (1, 2, 1, 1)]
    inputs.extend((cx.temp(slots, 5), cx.temp(layout.nefc_max, 1)))
    dest = emit(cx, model.opt.cone, *inputs).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def kernel(candidate, geom, dim, address, friction, force):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((candidate, geom, dim, address, friction, force)):
            nisa.dma_copy(dst=tiles[index], src=source)
        execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dest])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], (np.int32,) * 4 + (np.float32,) * 2)
