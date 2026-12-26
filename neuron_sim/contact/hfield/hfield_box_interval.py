"""Build one box pair's uncompressed height-field candidate interval."""

from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.hfield_convex_route.reference import route
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_box_interval",
    summary="Uncompressed height-field candidate interval of one box pair from batched world poses.",
    reference=("write_interval",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def write_interval(layout, pair, hfield, box, hfield_xpos, hfield_xmat, box_xpos, box_xmat,
                   cand_dist, cand_pos, cand_frame):
    """Return updated buffers from batched world poses and the box's local hull."""
    records = contacts(hfield, box, hfield_xpos, hfield_xmat, box_xpos, box_xmat)
    return route(layout, pair, records, cand_dist, cand_pos, cand_frame)
