"""Ordered compliant triangle bindings between cloth and PBD surfaces."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_pbd_binding",
    summary="Two-way compliant binding between cloth and PBD triangles with ordered projection.",
    reference=("Surface", "SurfaceStep", "ClothPbdBinding", "advance"),
    kernel=("build", "Model", "SurfaceStep", "ClothPbdBinding", "SIDES", "BINDING", "emit", "advance"),
    static=(),
    host=(),
    device_entry="advance",
    status="simulator",
    internal=False,
    reference_entry="advance",
)
