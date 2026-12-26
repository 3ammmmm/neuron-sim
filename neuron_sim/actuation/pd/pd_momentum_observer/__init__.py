"""Momentum disturbance observer for coupled direct-drive implicit PD."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_momentum_observer",
    summary="Coupled implicit PD with a per-drive momentum disturbance observer.",
    reference=("History", "Result", "step"),
    kernel=("build", "BINDING", "History", "Result", "emit", "bind", "unpack", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
