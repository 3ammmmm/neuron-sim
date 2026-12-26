"""Implicit position drives at fixed Cartesian points for one linearized step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="task_position_pd",
    summary="Implicit position drives at fixed Cartesian points, one dense solve per environment.",
    reference=("step",),
    kernel=("build", "BINDING", "execute_ops", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="chip",
    internal=False,
)
