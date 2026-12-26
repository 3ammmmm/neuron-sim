"""Bounded allocation of an implicit generalized PD command."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_actuator_allocation",
    summary="Implicit generalized PD command allocated to bounded, weighted actuators by a free-set solve.",
    reference=("step",),
    kernel=("build", "BINDING", "execute_ops", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
