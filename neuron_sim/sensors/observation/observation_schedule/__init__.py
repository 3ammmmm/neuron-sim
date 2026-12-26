"""Asynchronous observation delivery with per-group periods, phases and delays."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="observation_schedule",
    summary="Sample, queue and deliver one frame of grouped observations with periodic clocks and delays.",
    reference=("ScheduleResult", "observation_schedule"),
    kernel=("build", "BINDING", "BASE", "LIMBS", "ScheduleResult", "emit", "bind", "advance", "observation_schedule"),
    static=(),
    host=(),
    device_entry="observation_schedule",
    status="chip",
    internal=False,
)
