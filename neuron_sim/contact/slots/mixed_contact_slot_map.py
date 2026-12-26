"""Emit the source candidate and validity of each mixed-condim contact slot."""

import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import uncapped_contact_slot_indices as fixed
from neuron_sim.contact.core.contact_compact.kernel import _repeat
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mixed_contact_slot_map",
    summary="Write the source candidate and validity of each mixed-condim contact slot in the caller's context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def _ranked(cx, candidates, slots, distances, active, source, valid):
    """The two minima, retaining only indices rather than record packets."""
    width = len(candidates)
    depth, indices, scores, mask = (cx.temp(1, width) for _ in range(4))
    best = cx.temp(1, 1)
    winner = cx.temp(1, 1, nl.int32)
    cx.issue('fill', depth, depth, float('inf'))
    for local, index in enumerate(candidates):
        cx.issue('fill', indices.cols(local), indices.cols(local), index)
        cx.issue('copy_if', depth.cols(local), distances.rows(index, 1), active.rows(index, 1))
    for slot in slots:
        bit = valid.rows(slot, 1)
        cx.issue('min_cols', best, depth)
        cx.issue('lt', bit, best, float('inf'))
        _repeat(cx, best, scores)
        cx.issue('greater', mask, depth, scores)
        cx.issue('fill', scores, scores, float('inf'))
        cx.issue('lt', mask, mask, 1)
        cx.issue('copy_if', scores, indices, mask)
        cx.issue('min_cols', best, scores)
        cx.issue('copy', winner, best)
        cx.issue('copy_if', source.rows(slot, 1), winner, bit)
        _repeat(cx, best, mask)
        cx.issue('greater', mask, scores, mask)
        cx.issue('lt', mask, mask, 1)
        cx.issue('fill', scores, scores, float('inf'))
        cx.issue('copy_if', depth, scores, mask)
    for tile in (best, winner, depth, indices, scores, mask):
        cx.release(tile)


def emit(cx, layout, params, cand_dist, pair_hit, source, valid):
    """Write resident [slot,1] int32 tiles; holes are (-1,0). Inputs stay live."""
    if not layout.ncon_max:
        return
    cx.issue('fill', source, source, -1)
    active = cx.temp(layout.ncand, 1)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            for index in range(start, start + width):
                row = active.rows(index, 1)
                cx.issue('lt', row, cand_dist.rows(index, 1), float(np.float32(params.includemargin[index])))
                cx.issue('mul', row, row, pair_hit.rows(pair, 1))
    for dim in sorted(set(params.dim)):
        candidates = [index for index, value in enumerate(params.dim) if value == dim]
        slots = [slot for slot, value in enumerate(layout.contact_dim) if value == dim]
        if not slots:
            continue
        if len(slots) < len(candidates):
            _ranked(cx, candidates, slots, cand_dist, active, source, valid)
        else:
            payload = cx.temp(1, 1, nl.int32)
            for local, index in enumerate(candidates):
                bit = active.rows(index, 1)
                cx.issue('fill', payload, payload, index)
                fixed.emit(cx, source, slots[0], local, payload, bit)
                cx.issue('copy', valid.rows(slots[local], 1), bit)
            cx.release(payload)
    cx.release(active)
