"""Implicit joint PD with a rigid tool at a frozen task frame."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_payload",
    summary="Runtime rigid-tool transport and coupled force-limited implicit joint PD.",
    reference=("PayloadResult", "step"),
    kernel=("build", "BINDING", "PayloadResult", "execute_ops", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
