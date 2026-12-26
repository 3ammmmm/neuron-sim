"""Compliant XPBD projection of tetrahedral Green-Lagrange shear components."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_tet_shear",
    summary="Jacobi XPBD projection of tetrahedral shear strain for selected material axis pairs.",
    reference=("TetShearStep", "pbd_tet_shear"),
    kernel=("build", "TetShearStep", "BINDING", "emit", "pbd_tet_shear"),
    static=(),
    host=(),
    device_entry="pbd_tet_shear",
    status="simulator",
    internal=False,
)
