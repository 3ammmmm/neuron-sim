"""Batched raw-action delay ring with per-environment actuator calibration."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="action_delay_batch",
    summary="One-frame ring buffer for delayed actions with per-environment actuator calibration.",
    reference=("action_delay_batch",),
    kernel=("build", "BINDING", "emit", "action_delay_batch"),
    static=(),
    host=(),
    device_entry="action_delay_batch",
    status="simulator",
    internal=False,
)
