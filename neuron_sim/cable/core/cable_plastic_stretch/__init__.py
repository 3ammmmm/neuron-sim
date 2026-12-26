"""Unilateral axial cable response with irreversible stretch and linear hardening."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_plastic_stretch",
    summary="Unilateral cable tension with irreversible plastic stretch, linear hardening and nodal loads.",
    reference=("PlasticStretch", "run"),
    kernel=("build", "PlasticStretch", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
