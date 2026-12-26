"""Linear cloth stitches between material points on independently meshed edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_seam",
    summary="Spring and dashpot stitches between material points on two independently meshed cloth edges.",
    reference=("ClothSeam", "cloth_seam"),
    kernel=("build", "ClothSeam", "BINDING", "emit", "prepare", "cloth_seam"),
    static=(),
    host=(),
    device_entry="cloth_seam",
    status="simulator",
    internal=False,
)
