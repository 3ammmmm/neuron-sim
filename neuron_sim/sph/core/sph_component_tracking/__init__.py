"""Connected SPH particle regions with persistent component identities across frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_component_tracking",
    summary="Connected SPH regions, their statistics and one-to-one component identity matching between frames.",
    reference=("ComponentHistory", "sph_component_tracking"),
    kernel=("build", "BINDING", "ComponentHistory", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
