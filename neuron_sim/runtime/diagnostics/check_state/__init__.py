"""Per-environment bad-state check on position, velocity and acceleration magnitudes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="check_state",
    summary="Per-environment bad-state check on position, velocity and acceleration magnitudes.",
    reference=("run",),
    kernel=("build", "emit", "sbuf_bytes"),
    static=("BINDING",),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
