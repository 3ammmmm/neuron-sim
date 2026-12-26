"""Opt-in sensor sample-and-hold with per-sensor interval and delay."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_schedule",
    summary="Opt-in sensor sample-and-hold: exact rational clocks, delayed delivery and one observation commit.",
    reference=("stamps", "run"),
    kernel=("build", "emit"),
    static=("STAGES", "KEY", "LIMBS", "BASE", "HISTORY", "BINDING", "Channel", "channels", "fields"),
    host=("configure", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
