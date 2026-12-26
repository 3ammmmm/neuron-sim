"""Barycentric cloth attachments to moving anchor frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_attachment",
    summary="Spring and dashpot forces between barycentric cloth points and moving anchor frames.",
    reference=("ClothAttachment", "cloth_attachment"),
    kernel=("build", "BINDING", "ClothAttachment", "emit", "cloth_attachment"),
    static=(),
    host=(),
    device_entry="cloth_attachment",
    status="chip",
    internal=False,
)
