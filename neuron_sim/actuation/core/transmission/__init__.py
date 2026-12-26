"""Actuator lengths and transmission moments for joint, tendon and site transmissions."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="transmission",
    summary="Actuator lengths and dense moment rows for joint, tendon and site transmissions.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING", "tables"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
