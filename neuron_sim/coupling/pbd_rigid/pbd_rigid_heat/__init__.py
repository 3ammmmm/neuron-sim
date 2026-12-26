"""Backward Euler heat exchange between PBD material points and rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_heat",
    summary="Backward Euler heat exchange between PBD material points and rigid bodies.",
    reference=("RigidHeat", "pbd_rigid_heat"),
    kernel=("build", "BINDING", "RigidHeat", "emit", "frame", "pbd_rigid_heat"),
    static=(),
    host=(),
    device_entry="pbd_rigid_heat",
    status="simulator",
    internal=False,
)
