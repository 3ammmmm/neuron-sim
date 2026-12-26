"""Two-sided SPH mass and momentum exchange through moving porous cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_porous_cloth",
    summary="Exchange SPH mass and momentum across both sides of moving porous cloth triangles.",
    reference=("sph_porous_cloth",),
    kernel=("build", "BINDING", "emit", "prepare", "unpack", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
