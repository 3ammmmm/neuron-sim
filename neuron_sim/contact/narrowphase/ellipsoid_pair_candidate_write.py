"""Write a supplied ellipsoid–ellipsoid record into resident candidate tables."""

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ellipsoid_pair_candidate_write",
    summary="Write one ellipsoid-ellipsoid contact record and its pair hit into resident candidate tables.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, family, offset, record):
    """Borrow disjoint valid/dist/pos/frame rows of widths 1/1/3/9, in frame row order."""
    if not 0 <= offset < family.pairs.stop - family.pairs.start:
        raise IndexError('pair offset outside family')
    valid, dist, pos, frame = record
    cx.issue('copy', cx.fields['pair_hit'].rows(family.pairs.start + offset, 1), valid)
    slot = family.slots.start + offset
    for name, source, inactive in (('cand_dist', dist, CONTACT_INACTIVE_DIST), ('cand_pos', pos, 0),
                                   ('cand_frame', frame, 0)):
        target = cx.fields[name].rows(slot, 1)
        cx.issue('fill', target, target, inactive)
        for column in range(target.shape[1]):
            cx.issue('copy_if', target.cols(column), source.cols(column), valid)
