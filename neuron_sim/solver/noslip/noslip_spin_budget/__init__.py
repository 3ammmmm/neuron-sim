"""Fixed-load friction correction for two tangents and normal spin."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="noslip_spin_budget",
    summary="Fixed-load friction correction for two tangents and normal spin under a shared impulse budget.",
    reference=("noslip_spin_budget",),
    kernel=("build", "BINDING", "execute_ops", "emit", "noslip_spin_budget"),
    static=(),
    host=(),
    device_entry="noslip_spin_budget",
    status="simulator",
    internal=False,
)
