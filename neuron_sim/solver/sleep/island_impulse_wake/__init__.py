"""Wake sleeping islands from applied contact impulses and propagate the wake through links."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="island_impulse_wake",
    summary="Wakes sleeping islands from one frame of applied contact impulses, without integration.",
    reference=("WakeResult", "run"),
    kernel=("build", "WakeResult", "BINDING", "execute_ops", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
