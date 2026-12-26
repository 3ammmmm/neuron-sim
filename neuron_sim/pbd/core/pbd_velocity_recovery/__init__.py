"""Recover PBD particle velocities after constraint projection."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_velocity_recovery",
    summary="Particle velocities from original and projected positions, zero for fixed points and padding.",
    reference=("pbd_velocity_recovery",),
    kernel=("build", "BINDING", "emit", "pbd_velocity_recovery"),
    static=(),
    host=(),
    device_entry="pbd_velocity_recovery",
    status="simulator",
    internal=False,
)
