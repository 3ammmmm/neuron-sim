"""Gain-scheduled PI control of independent DC motor windings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="current_gain_schedule",
    summary="Batched gain-scheduled PI control of independent DC motor windings.",
    reference=("CurrentHistory", "CurrentScheduleResult", "run"),
    kernel=("build", "CurrentHistory", "CurrentScheduleResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
