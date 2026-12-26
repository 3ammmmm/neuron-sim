"""Explicit heat exchange between attached cloth triangles and rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cloth_rigid_heat",
    summary="Explicit centroid heat exchange between attached cloth triangles and rigid bodies.",
    reference=("ClothRigidHeat", "ClothRigidHeatFixed", "cloth_rigid_heat", "cloth_rigid_heat_fixed"),
    kernel=("build", "ClothRigidHeat", "ClothRigidHeatFixed", "BINDING", "HeatSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
