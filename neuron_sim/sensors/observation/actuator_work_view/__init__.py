"""Actuator power and signed work ledgers grouped per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_work_view",
    summary="Compute actuator power and signed work ledgers per actuator group from one pre-integration frame.",
    reference=("Ledger", "ActuatorWorkView", "actuator_work_view"),
    kernel=("build", "Ledger", "ActuatorWorkView", "BINDING", "WorkKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
