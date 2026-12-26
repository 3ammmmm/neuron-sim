"""Explicit conservative heat exchange between MPM particles and rigid samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_rigid_heat",
    summary="Conservative quadratic heat exchange between MPM particles and rigid body samples on a dense grid.",
    reference=("RigidHeat", "run"),
    kernel=("build", "BINDING", "HeatData", "Grid", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
