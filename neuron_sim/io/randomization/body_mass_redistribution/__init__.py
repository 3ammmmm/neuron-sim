"""Box-constrained redistribution of mass in independent rigid-body groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="body_mass_redistribution",
    summary="Per-environment mass redistribution within body groups, preserving group mass and first moments.",
    reference=("body_mass_redistribution",),
    kernel=("build", "BINDING", "bind", "body_mass_redistribution", "emit"),
    static=(),
    host=(),
    device_entry="body_mass_redistribution",
    status="simulator",
    internal=False,
)
