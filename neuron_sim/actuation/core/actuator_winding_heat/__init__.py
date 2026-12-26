"""Coupled electrical and thermal winding step within each drive."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="actuator_winding_heat",
    summary="Coupled electrical and thermal winding step within each drive.",
    reference=("WindingHeatResult", "run"),
    kernel=("build", "Spec", "BINDING", "WindingHeatResult", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
