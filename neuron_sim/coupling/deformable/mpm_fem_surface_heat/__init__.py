"""Explicit heat exchange between MPM particles and material points on deforming FEM triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fem_surface_heat",
    summary="One explicit particle and deforming FEM surface heat step followed by the MPM heat capacity curve.",
    reference=("SurfaceHeat", "run"),
    kernel=("build", "SurfaceHeat", "emit", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
