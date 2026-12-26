"""Frame-local noslip requests, island wake and post-solve correction."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_sleep",
    summary="Frame-local no-slip requests, island wake and post-solve tangential correction.",
    reference=("NoslipSleepResult", "run"),
    kernel=("build", "NoslipSleepResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
