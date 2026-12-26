"""Compliant triangular membranes with directional plastic flow."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_membrane_plasticity",
    summary="Triangular membrane plastic flow followed by Jacobi XPBD projection of the membrane modes.",
    reference=("MembraneStep", "pbd_membrane_plasticity"),
    kernel=("build", "MembraneStep", "Model", "BINDING", "emit", "prepare", "unpack", "pbd_membrane_plasticity"),
    static=(),
    host=(),
    device_entry="pbd_membrane_plasticity",
    status="simulator",
    internal=False,
)
