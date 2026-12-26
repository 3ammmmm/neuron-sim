"""Coupled XPBD intervals on the three material normal strains of a tetrahedron."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_principal_limits",
    summary="Jacobi XPBD projection of tetrahedral normal strains into coupled lower and upper limits.",
    reference=("PrincipalLimitsStep", "pbd_principal_limits"),
    kernel=("build", "PrincipalLimitsStep", "BINDING", "AXES", "emit", "pbd_principal_limits"),
    static=(),
    host=(),
    device_entry="pbd_principal_limits",
    status="simulator",
    internal=False,
)
