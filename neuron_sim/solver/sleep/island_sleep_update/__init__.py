"""Frame-local sleep state for batched maximal-coordinate rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="island_sleep_update",
    summary="Frame-local connectivity and sleep transition for batched maximal-coordinate rigid bodies.",
    reference=("SleepResult", "run"),
    kernel=("build", "BINDING", "SleepResult", "execute_ops", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
