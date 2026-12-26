"""Coupled backward Euler axial response on a static cable graph."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_axial_implicit",
    summary="One coupled backward Euler axial step with tensions, node loads and support reactions.",
    reference=("CableAxialImplicit", "run"),
    kernel=("build", "CableAxialImplicit", "BINDING", "emit", "prepare", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
