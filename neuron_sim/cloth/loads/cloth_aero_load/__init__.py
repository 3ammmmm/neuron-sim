"""Two-sided aerodynamic loading of moving cloth triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_aero_load",
    summary="Two-sided aerodynamic pressure and drag forces on moving cloth triangles and their nodes.",
    reference=("ClothAeroLoad", "cloth_aero_load"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)
