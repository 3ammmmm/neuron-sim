"""Two-way SPH and FEM wall exchange at material points of a moving triangle mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_wall",
    summary="Exchange SPH pressure and viscous loads with a moving FEM triangle wall and advance both sides.",
    reference=("WallStep", "sph_fem_wall"),
    kernel=("build", "WallStep", "Model", "State", "emit", "bind", "run", "sph_fem_wall"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
