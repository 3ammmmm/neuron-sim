"""Explicit-LOD sampling of runtime RGB mip chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_mip_sample",
    summary="Explicit-LOD filtering of shared RGB mip chains on trn2.",
    reference=("sample_texture_mip",),
    kernel=("build", "BINDING", "TextureSpec", "bind", "emit", "sample_texture_mip"),
    static=(),
    host=(),
    device_entry="sample_texture_mip",
    status="chip",
    internal=False,
)
