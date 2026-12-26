"""Replay a capsule–ellipsoid contact record into the caller's resident candidate tables."""

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capsule_ellipsoid_record_store",
    summary="Write one capsule-ellipsoid contact record into its resident candidate slot.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, geom_pair, record):
    """Borrow disjoint (valid, dist, pos, frame) rows of widths 1/1/3/9.

    geom_pair and its include margin are static. The frame is already in
    capsule-to-ellipsoid order. Only the selected row of cx.fields is changed.
    """
    model = model.cast('float32')
    layout = make_contact_layout(model)
    slots = [family.slots.start + offset for family in layout.families if family.name == 'capsule_ellipsoid'
             for offset, pair in enumerate(layout.pair_geom[family.pairs]) if tuple(pair) == tuple(geom_pair)]
    if len(slots) != 1:
        raise ValueError(f'Expected one capsule–ellipsoid slot for ordered geom pair {geom_pair}')
    slot = slots[0]
    inactive = max(CONTACT_INACTIVE_DIST, float(make_contact_params(model).includemargin[slot]))
    valid, dist, pos, frame = record
    for name, source, default in (('cand_dist', dist, inactive), ('cand_pos', pos, 0.), ('cand_frame', frame, 0.)):
        target = cx.fields[name].rows(slot, 1)
        cx.issue('fill', target, target, default)
        for col in range(target.shape[1]):
            cx.issue('copy_if', target.cols(col), source.cols(col), valid)
