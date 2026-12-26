"""Anisotropic linear fluid drag on piecewise straight cables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_drag",
    summary="Anisotropic linear fluid drag forces and dissipated power on cable edges.",
    reference=("CableDrag", "run"),
    kernel=("build", "CableDrag", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
