"""Transverse shear of directed cable segments with independent material frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_shear",
    summary="Material-frame transverse shear loads on directed cable segments, reduced onto nodes.",
    reference=("CableShear", "run"),
    kernel=("build", "CableShear", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
