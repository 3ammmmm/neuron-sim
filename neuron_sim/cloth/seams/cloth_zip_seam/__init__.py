"""Progress-controlled stitches along two material polylines."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_zip_seam",
    summary="A zipper that closes stitches between two cloth polylines as a progress value advances or reverses.",
    reference=("ClothZipSeam", "cloth_zip_seam"),
    kernel=("build", "BINDING", "ClothZipSeam", "emit", "prepare", "unpack", "cloth_zip_seam"),
    static=(),
    host=(),
    device_entry="cloth_zip_seam",
    status="simulator",
    internal=False,
)
