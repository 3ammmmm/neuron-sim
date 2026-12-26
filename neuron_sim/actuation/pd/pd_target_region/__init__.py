"""Implicit normal feedback towards a closed ellipsoidal target region."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_target_region",
    summary="Implicit normal feedback that drives a point towards a closed ellipsoid.",
    reference=("RegionResult", "step"),
    kernel=("build", "BINDING", "RegionResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
