"""Spotlight cone weights, percentage-closer shadows and linear direct lighting of surface points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="spotlight_shading",
    summary="Spotlight cone weights, percentage-closer shadows and linear direct lighting of surface points.",
    reference=("SpotlightShading", "spotlight_shading"),
    kernel=("build", "BINDING", "SpotlightShading", "bind", "emit", "spotlight_shading"),
    static=(),
    host=(),
    device_entry="spotlight_shading",
    status="simulator",
    internal=False,
)
