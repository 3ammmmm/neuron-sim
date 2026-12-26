"""Time at which each of the four RK4 derivative evaluations reads the clock."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_stage_time",
    summary="Time of one RK4 derivative evaluation, measured from the step-start time.",
    reference=("rk4_stage_time",),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
