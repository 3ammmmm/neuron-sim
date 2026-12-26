"""Atomic external state writes and a world-frame step on the touched sleep islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_state_write",
    summary="Applies atomic external body state writes, then steps only the touched dynamic islands.",
    reference=("StateWriteResult", "run"),
    kernel=("build", "BINDING", "StateWriteResult", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
