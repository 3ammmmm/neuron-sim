"""Signed dihedral springs on ordered triangle pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_hinge_bending",
    summary="Signed dihedral springs on ordered triangle pairs.",
    reference=("HingeBending", "cloth_hinge_bending"),
    kernel=("build", "HingeBending", "BINDING", "PI", "emit", "cloth_hinge_bending"),
    static=(),
    host=(),
    device_entry="cloth_hinge_bending",
    status="simulator",
    internal=False,
)
