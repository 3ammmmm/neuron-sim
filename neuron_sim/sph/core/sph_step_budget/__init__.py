"""Per-environment SPH stability bounds and uniform substep allocation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_step_budget",
    summary="Per-environment SPH stability time-step limits and uniform substep counts.",
    reference=("sph_step_budget",),
    kernel=("build", "BINDING", "emit", "sph_step_budget"),
    static=(),
    host=(),
    device_entry="sph_step_budget",
    status="simulator",
    internal=False,
)
