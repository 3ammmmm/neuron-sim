"""Frictionless point guides with static connectivity and per-frame cable controls."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_guide",
    summary="Frictionless point guides with static connectivity and per-frame cable controls.",
    reference=("CableGuide", "run"),
    kernel=("build", "GuideModel", "CableGuide", "BINDING", "emit", "frame", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
