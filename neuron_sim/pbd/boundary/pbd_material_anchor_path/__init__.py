"""Prescribed material paths on a deforming triangle mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_material_anchor_path",
    summary="XPBD step that drives material points along prescribed paths across a deforming triangle mesh.",
    reference=("MaterialAnchorPath", "pbd_material_anchor_path"),
    kernel=("build", "MaterialAnchorPath", "BINDING", "Model", "emit", "prepare", "unpack",
            "pbd_material_anchor_path"),
    static=(),
    host=(),
    device_entry="pbd_material_anchor_path",
    status="simulator",
    internal=False,
)
