"""Conservative thermal contacts between cable ends and rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_rigid_heat",
    summary="Conservative heat exchange through thermal contacts between cable ends and rigid bodies.",
    reference=("CableRigidHeat", "run"),
    kernel=("build", "CableRigidHeat", "BINDING", "HeatSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
