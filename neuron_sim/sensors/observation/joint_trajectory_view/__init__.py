"""Cubic joint position and velocity snapshots between two timed state frames."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_trajectory_view",
    summary="Interpolate joint positions and velocities between two timed states with Hermite cubics.",
    reference=("joint_trajectory_view",),
    kernel=("build", "BINDING", "emit", "bind", "result", "joint_trajectory_view"),
    static=(),
    host=(),
    device_entry="joint_trajectory_view",
    status="simulator",
    internal=False,
)
