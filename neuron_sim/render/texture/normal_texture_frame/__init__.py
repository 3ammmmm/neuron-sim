"""Batched tangent-space normal mapping on world-space triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="normal_texture_frame",
    summary="Runtime-bound tangent frames and tangent-space normal mapping on trn2.",
    reference=("NormalTextureFrame", "normal_texture_frame"),
    kernel=("build", "NormalTextureFrame", "BINDING", "bind", "emit", "normal_texture_frame"),
    static=(),
    host=(),
    device_entry="normal_texture_frame",
    status="simulator",
    internal=False,
)
