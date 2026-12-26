"""Finite-resistance heat exchange between moving FEM faces and rigid thermal reservoirs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rigid_heat",
    summary="Finite-resistance heat exchange between moving FEM faces and rigid thermal reservoirs.",
    reference=("FemRigidHeat", "fem_rigid_heat"),
    kernel=("build", "FemRigidHeat", "BINDING", "emit", "HeatKernel", "fem_rigid_heat"),
    static=(),
    host=(),
    device_entry="fem_rigid_heat",
    status="simulator",
    internal=False,
)
