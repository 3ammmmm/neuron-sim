"""Weighted current projection for groups of motor windings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="shared_current_limit",
    summary="Projects motor winding currents onto box bounds and shared squared-current group budgets.",
    reference=("SharedCurrentResult", "run"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
