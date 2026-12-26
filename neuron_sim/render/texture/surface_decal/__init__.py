"""Oriented box decals on batched world-space surfaces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="surface_decal",
    summary="Oriented box decals with layer-major receiver tiles and runtime atlas gathers.",
    reference=("SurfaceDecal", "surface_decal"),
    kernel=("build", "SurfaceDecal", "BINDING", "DecalSpec", "bind", "emit", "surface_decal"),
    static=(),
    host=(),
    device_entry="surface_decal",
    status="simulator",
    internal=False,
)
