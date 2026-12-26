"""Frame-local Newton islands on assembled, fixed-slot constraint data."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="newton_islands",
    summary="Frame-local tree components solved as independently stopped Newton islands.",
    reference=("Islands", "decompose", "run"),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
