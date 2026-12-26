"""Signed bending constraints on pairs of oriented triangles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_dihedral",
    summary="One PBD step of prediction, Jacobi projections of signed dihedral angles and velocity recovery.",
    reference=("DihedralStep", "pbd_dihedral"),
    kernel=("build", "DihedralStep", "BINDING", "emit", "pbd_dihedral"),
    static=(),
    host=(),
    device_entry="pbd_dihedral",
    status="simulator",
    internal=False,
)
