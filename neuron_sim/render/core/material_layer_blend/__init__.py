"""Blend material layers per pixel in a shared tangent frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_layer_blend",
    summary="Blend colour, roughness and tangent-space normals of material layers per pixel.",
    reference=("MaterialBlend", "run"),
    kernel=("build", "BINDING", "MaterialBlend", "BlendSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
