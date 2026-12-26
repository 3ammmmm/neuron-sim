"""Nearest-neighbour lookup in shared 2-D RGB textures."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_sample",
    summary="Nearest-neighbour RGB lookup in shared 2-D textures, packed for NKI.",
    reference=("sample_texture",),
    kernel=("build", "BINDING", "TextureSpec", "bind", "emit", "sample_texture"),
    static=(),
    host=(),
    device_entry="sample_texture",
    status="chip",
    internal=False,
)
