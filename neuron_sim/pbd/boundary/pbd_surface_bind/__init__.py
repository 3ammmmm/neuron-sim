"""Compliant particle attachments to moving barycentric surface points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_surface_bind",
    summary="Sequential compliant XPBD attachment of particles to barycentric points on moving triangles.",
    reference=("SurfaceBind", "pbd_surface_bind"),
    kernel=("build", "SurfaceBind", "BINDING", "emit", "pbd_surface_bind"),
    static=(),
    host=(),
    device_entry="pbd_surface_bind",
    status="simulator",
    internal=False,
)
