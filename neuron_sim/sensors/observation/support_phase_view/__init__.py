"""Support phases of contact ends with debounced touchdown and liftoff, timers and gait period."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="support_phase_view",
    summary="Track per-end support and air time, debounced touchdown and liftoff, period and duty factor.",
    reference=("SupportPhase", "support_phase_view"),
    kernel=("build", "BINDING", "REAL", "BITS", "SupportPhase", "emit", "SupportStream"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
