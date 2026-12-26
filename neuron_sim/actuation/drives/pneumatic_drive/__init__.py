"""Single-chamber dry-air actuators with one-way supply and exhaust ports."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pneumatic_drive",
    summary="Advance air mass and temperature of single-chamber pneumatic actuators and their piston force.",
    reference=("PneumaticResult", "run"),
    kernel=("build", "PneumaticResult", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
