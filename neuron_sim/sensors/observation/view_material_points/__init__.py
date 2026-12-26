"""World-space position, velocity and acceleration of points fixed to rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_material_points",
    summary="Transport rigid-body motion to requested body-fixed points per environment.",
    reference=("MaterialPoints", "view_material_points"),
    kernel=("build", "MaterialPoints", "BINDING", "bind", "emit", "view_material_points"),
    static=(),
    host=(),
    device_entry="view_material_points",
    status="simulator",
    internal=False,
)
