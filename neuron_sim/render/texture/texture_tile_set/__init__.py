"""Sparse UV tile sampling across independently stored mip chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_tile_set",
    summary="Filters weighted UV footprints across sparse tiles that each map to their own mip chain.",
    reference=("sample_texture_tile_set",),
    kernel=("build", "BINDING", "TextureSpec", "bind", "emit", "sample_texture_tile_set"),
    static=(),
    host=(),
    device_entry="sample_texture_tile_set",
    status="simulator",
    internal=False,
)
