"""Backward-Euler step of coupled winding current and temperature."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="winding_implicit_thermal",
    summary="Backward-Euler step of coupled motor winding current and temperature with temperature-dependent resistance.",
    reference=("WindingResult", "run"),
    kernel=("build", "BINDING", "WindingResult", "ROUNDS", "emit", "bind", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
