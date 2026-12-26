"""Batched first-order drives with piecewise constant control."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_lag",
    summary="One step of batched first-order drives with rise and release time constants and an affine force.",
    reference=("DriveResult", "run"),
    kernel=("build", "BINDING", "DriveSpec", "DriveResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
