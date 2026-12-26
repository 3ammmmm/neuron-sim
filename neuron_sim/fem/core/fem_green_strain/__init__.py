"""Green-Lagrange strain of tetrahedral deformation gradients."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_green_strain",
    summary="Material strain of each tetrahedron from its deformation gradient, zero where the reference is invalid.",
    reference=("fem_green_strain",),
    kernel=("build", "BINDING", "emit", "fem_green_strain"),
    static=(),
    host=(),
    device_entry="fem_green_strain",
    status="chip",
    internal=False,
)
