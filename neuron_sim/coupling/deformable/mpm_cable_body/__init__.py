"""Quadratic PIC, axial cable exchange and rigid anchor integration in one step."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_cable_body",
    summary="One explicit quadratic PIC, axial cable and rigid anchor step.",
    reference=("MpmCableBodyStep", "run"),
    kernel=("build", "Cable", "Body", "Step", "BINDING", "Model", "emit", "prepare", "result", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
