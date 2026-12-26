"""Rebuild a single heightfield–capsule pair's uncompressed candidate slots."""

from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair
from neuron_sim.contact.hfield.hfield_capsule_scatter.reference import scatter
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="hfield_capsule_pair_slots",
    summary="Rebuild the uncompressed candidate slots of one height-field capsule pair.",
    reference=("pair_slots",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)


def pair_slots(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size, geom,
               intervals, cand_dist, cand_pos, cand_frame, margin=0, ccd_iterations=35, ccd_tolerance=1e-6):
    """Return updated buffers; intervals[prism] gives its absolute (start, width)."""
    records = hfield_capsule_pair(hfield, hfield_pos, hfield_mat, capsule_pos, capsule_mat, capsule_size,
                                  geom, margin, ccd_iterations, ccd_tolerance)
    return scatter(cand_dist, cand_pos, cand_frame, intervals, records)
