"""Frictionless rigid sliders on a frozen piecewise-linear cable material chain."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rigid_slider",
    summary="Ordered rigid slider velocity projection and material transport on a frozen cable chain.",
    reference=("SliderStep", "run"),
    kernel=("build", "SliderStep", "emit", "pack", "unpack", "run"),
    static=("STAGES", "BINDING"),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
