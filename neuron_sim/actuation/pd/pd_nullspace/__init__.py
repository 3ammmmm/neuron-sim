"""Hierarchical implicit PD for a frozen task Jacobian and scalar joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_nullspace",
    summary="Batched hierarchical implicit PD with a runtime mass and task Jacobian.",
    reference=("step",),
    kernel=("build", "BINDING", "emit", "execute_ops", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
)
