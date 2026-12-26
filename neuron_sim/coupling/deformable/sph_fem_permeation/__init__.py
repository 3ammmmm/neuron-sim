"""Conservative SPH mass and momentum exchange through moving porous FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_fem_permeation",
    summary="Exchange SPH mass and momentum through moving porous FEM surface triangles.",
    reference=("sph_fem_permeation",),
    kernel=("build", "emit", "prepare", "unpack", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
