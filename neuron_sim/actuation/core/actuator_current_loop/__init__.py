"""Sampled PI current control with back-EMF compensation and voltage tracking."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_current_loop",
    summary="One step of PI current control and the motor winding update under bus and voltage limits.",
    reference=("CurrentLoopResult", "run"),
    kernel=("build", "CurrentLoopResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
