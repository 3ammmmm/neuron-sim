"""Implicit transmission feedback with primary/standby drive history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_pd_transfer",
    summary="Implicit transmission feedback with lagged activation and primary to standby drive transfer.",
    reference=("TransferResult", "step"),
    kernel=("build", "BINDING", "TransferResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
