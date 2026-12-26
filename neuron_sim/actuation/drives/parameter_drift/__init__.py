"""Mean-reverting parameter drift driven by external innovations."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="parameter_drift",
    summary="Exact mean-reverting parameter drift with clipped published values.",
    reference=("parameter_drift",),
    kernel=("build", "BINDING", "DriftSpec", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
