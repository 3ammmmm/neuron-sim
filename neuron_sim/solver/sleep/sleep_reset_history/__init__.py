"""Reset sleep history at an episode boundary."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_reset_history",
    summary="Commit episode reset targets and clear the sleep history of every island the reset touches.",
    reference=("ResetHistory", "run"),
    kernel=("build", "BINDING", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
