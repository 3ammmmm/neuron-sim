"""Final RK4 velocity update from the step-start velocity and the weighted increment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_final_velocity",
    summary="Add the timestep-weighted RK4 increment to the step-start velocity.",
    reference=("rk4_final_velocity",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
