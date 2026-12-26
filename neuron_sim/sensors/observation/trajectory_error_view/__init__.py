"""Target-frame tracking errors with duration-weighted RMS and peak history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="trajectory_error_view",
    summary="Compare poses and velocities with a moving target frame and keep error history.",
    reference=("TrajectoryErrorState", "TrajectoryErrorView", "trajectory_error_view"),
    kernel=("build", "BINDING", "TrajectoryErrorState", "TrajectoryErrorView", "bind", "trajectory_error_view",
            "emit"),
    static=(),
    host=(),
    device_entry="trajectory_error_view",
    status="simulator",
    internal=False,
)
