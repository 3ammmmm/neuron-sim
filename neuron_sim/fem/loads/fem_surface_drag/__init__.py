"""Two-sided quadratic drag on a moving linear FEM boundary mesh."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_surface_drag",
    summary="Two-sided quadratic fluid drag, nodal loads and dissipated power on a moving FEM boundary mesh.",
    reference=("FemSurfaceDrag", "fem_surface_drag"),
    kernel=("build", "BINDING", "FemSurfaceDrag", "emit", "DragKernel", "fem_surface_drag"),
    static=(),
    host=(),
    device_entry="fem_surface_drag",
    status="simulator",
    internal=False,
)
