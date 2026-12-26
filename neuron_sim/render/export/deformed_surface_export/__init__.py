"""Expand deformed nodes into a triangle list with smooth normals and split tangent frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="deformed_surface_export",
    summary="Expand deformed nodes into a triangle list with smooth normals and split tangent frames.",
    reference=("DeformedSurfaceExport", "deformed_surface_export"),
    kernel=("build", "DeformedSurfaceExport", "BINDING", "Surface", "bind", "emit", "deformed_surface_export"),
    static=(),
    host=(),
    device_entry="deformed_surface_export",
    status="simulator",
    internal=False,
)
