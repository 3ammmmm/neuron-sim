"""Compliant signed-volume projection for disjoint closed triangle meshes."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_surface_volume",
    summary="Resident XPBD projection of disjoint oriented closed surfaces.",
    reference=("SurfaceVolumeStep", "pbd_surface_volume"),
    kernel=("build", "SurfaceModel", "SurfaceVolumeStep", "BINDING", "emit", "pbd_surface_volume"),
    static=(),
    host=(),
    device_entry="pbd_surface_volume",
    status="simulator",
    internal=False,
)
