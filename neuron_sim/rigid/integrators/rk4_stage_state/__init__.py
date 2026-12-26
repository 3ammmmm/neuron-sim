"""Intermediate RK4 stage state built from the step-start state and one set of rates."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_stage_state",
    summary="Position, velocity, activation and time of one intermediate RK4 stage from the step-start state.",
    reference=("run",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
