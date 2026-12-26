"""Continuous XPBD twist limits between two mass-fitted material frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_region_twist",
    summary="Resident two-region polar fits, continuous twist and XPBD projection.",
    reference=("RegionTwist", "pbd_region_twist"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
