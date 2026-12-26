"""Per-environment inertial parameters from shared central tensors."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="randomize_inertia",
    summary="Transactional per-environment mass-distribution resets from immutable baseline body tensors.",
    reference=("randomize_inertia",),
    kernel=("build", "BINDING", "emit", "execute_ops", "randomize_inertia"),
    static=(),
    host=(),
    device_entry="randomize_inertia",
    status="chip",
    internal=False,
)
