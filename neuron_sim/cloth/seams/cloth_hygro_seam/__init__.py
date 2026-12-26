"""Reversible membrane swelling and differential bending at shared cloth edges."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_hygro_seam",
    summary="Moisture swelling of cloth triangles with moisture-driven bending springs at shared seam edges.",
    reference=("ClothHygroSeam", "cloth_hygro_seam"),
    kernel=("build", "ClothHygroSeam", "emit", "cloth_hygro_seam"),
    static=("STAGES", "BINDING", "edge_frames"),
    host=(),
    device_entry="cloth_hygro_seam",
    status="simulator",
    internal=False,
)
