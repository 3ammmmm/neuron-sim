"""Compliant two-way ties between FEM and cloth material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_cloth_coupling",
    summary="Zero-length spring-dampers between FEM and cloth material points that advance both meshes.",
    reference=("CoupledSide", "FemClothCoupling", "fem_cloth_coupling"),
    kernel=("build", "CoupledSide", "FemClothCoupling", "BINDING", "emit", "fem_cloth_coupling"),
    static=(),
    host=(),
    device_entry="fem_cloth_coupling",
    status="simulator",
    internal=False,
)
