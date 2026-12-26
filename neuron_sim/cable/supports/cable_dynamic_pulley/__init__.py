"""Two unilateral spans and a driven, travel-limited rotor per environment."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_dynamic_pulley",
    summary="Two unilateral spans and a driven, travel-limited rotor per environment.",
    reference=("CableDynamicPulley", "run"),
    kernel=("build", "CableDynamicPulley", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
