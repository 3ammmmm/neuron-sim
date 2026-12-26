"""External excitation of precomputed sleep islands."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sleep_excitation",
    summary="Estimate external velocity changes per sleeping island and wake islands whose load reaches a limit.",
    reference=("SINGLE", "ACCUMULATED", "History", "Excitation", "run"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
