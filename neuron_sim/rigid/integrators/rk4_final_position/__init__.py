"""Step-end position from the step-start configuration and the weighted RK4 tangent displacement."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_final_position",
    summary="Apply the weighted RK4 tangent displacement to the step-start configuration.",
    reference=("rk4_final_position",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
