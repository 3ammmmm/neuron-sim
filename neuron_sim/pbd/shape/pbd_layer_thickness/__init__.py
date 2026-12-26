"""Compliant signed thickness between two bound triangle samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_layer_thickness",
    summary="Resident Jacobi projection of signed thickness between bound triangle pairs.",
    reference=("LayerThickness", "pbd_layer_thickness"),
    kernel=("build", "Model", "LayerThickness", "BINDING", "emit", "pbd_layer_thickness"),
    static=(),
    host=(),
    device_entry="pbd_layer_thickness",
    status="simulator",
    internal=False,
)
