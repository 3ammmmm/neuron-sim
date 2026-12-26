"""External impulse accounting for MPM boundary projections."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_boundary_reactions",
    summary="Per-boundary MPM impulses with particle and material attribution, moments and virtual work.",
    reference=("Reactions", "mpm_boundary_reactions"),
    kernel=("build", "BINDING", "emit", "ReactionKernel"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
