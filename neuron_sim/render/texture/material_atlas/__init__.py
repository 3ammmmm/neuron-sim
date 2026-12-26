"""Material-local sampling of independently packed atlas levels."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_atlas",
    summary="Runtime material and mip rectangle lookup for packed RGB atlases.",
    reference=("sample_material_atlas",),
    kernel=("build", "BINDING", "AtlasSpec", "bind", "emit", "sample_material_atlas"),
    static=(),
    host=(),
    device_entry="sample_material_atlas",
    status="simulator",
    internal=False,
)
