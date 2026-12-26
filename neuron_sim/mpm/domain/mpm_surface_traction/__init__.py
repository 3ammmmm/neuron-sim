"""MPM surface loads on a supplied spatial stencil."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_surface_traction",
    summary="Pressure and tangential traction on transported particle areas, scattered with moments to the MPM grid.",
    reference=("SurfaceLoad", "mpm_surface_traction"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
