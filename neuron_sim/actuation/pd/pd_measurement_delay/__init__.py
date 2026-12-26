"""Timestamped scalar-joint feedback with constant-velocity extrapolation."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_measurement_delay",
    summary="Delayed timestamped joint feedback with constant-velocity extrapolation and a coupled implicit drive.",
    reference=("History", "Result", "step"),
    kernel=("build", "History", "Result", "BINDING", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
