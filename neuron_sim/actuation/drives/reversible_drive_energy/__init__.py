"""Piecewise constant-torque rotor dynamics with a reversible gearbox and energy totals."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="reversible_drive_energy",
    summary="Advance geared rotors through a reversible gearbox and account motor, load and recoverable energy.",
    reference=("ReversibleDriveResult", "run"),
    kernel=("build", "ReversibleDriveResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
