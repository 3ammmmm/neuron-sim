"""Join current base islands for the sleep decision, without advancing time."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_bridge",
    summary="Join current base islands over live body pairs for the sleep decision, without advancing time.",
    reference=("SleepBridge", "run"),
    kernel=("build", "BINDING", "SleepBridge", "Spec", "bind", "run", "emit"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
