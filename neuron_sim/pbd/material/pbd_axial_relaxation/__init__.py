"""Generalized Maxwell edges with sequential compliant XPBD projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_axial_relaxation",
    summary="Sequential Maxwell edge projection with one end-of-step material history commit.",
    reference=("AxialRelaxationStep", "pbd_axial_relaxation"),
    kernel=("build", "AxialRelaxationStep", "Model", "BINDING", "emit", "prepare", "unpack", "pbd_axial_relaxation"),
    static=(),
    host=(),
    device_entry="pbd_axial_relaxation",
    status="simulator",
    internal=False,
)
