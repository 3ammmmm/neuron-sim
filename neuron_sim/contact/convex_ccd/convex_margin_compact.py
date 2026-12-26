"""Assemble one separated convex pair's fixed slots in the producer's Context."""

from neuron_sim.contact.core.contact_compact import kernel as _contact_compact
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="convex_margin_compact",
    summary="Assemble one separated convex pair's fixed slots in the producer's Context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, params, pair, candidates, detected, outputs):
    """Write pair-local contact rows and ncon; input fields use model-wide indices.

    Row i of the runtime detection tile corresponds to candidates[i]. Outputs
    are caller-owned fixed slots (not a capacity-ranked or global contact list).
    """
    if detected.shape != (len(candidates), 1):
        raise ValueError('one detection bit per candidate required')
    hit = cx.fields['pair_hit'].rows(pair, 1)
    bit, valid, count = (cx.temp(1, 1) for _ in range(3))
    cx.issue('fill', count, count, 0)
    for row, candidate in enumerate(candidates):
        cx.issue('fill', valid, valid, 0)
        cx.issue('copy', bit, detected.rows(row, 1))
        cx.issue('copy_if', valid, bit, hit)
        parts = ((name, outputs['contact_' + name].rows(row, 1)) for name in _contact_compact._WIDTH)
        _contact_compact._record(cx, cx.fields, params, int(candidate), valid, parts)
        cx.issue('add', count, count, valid)
    cx.issue('copy', outputs['ncon'], count)
    cx.release(count)
    cx.release(valid)
    cx.release(bit)
