"""Compliant signed-volume budgets over ordered, overlapping sets of tetrahedra."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_region_volume",
    summary="Ordered XPBD projection of signed volume budgets over overlapping tetrahedral regions.",
    reference=("RegionVolumeStep", "project"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    reference_entry="project",
)
