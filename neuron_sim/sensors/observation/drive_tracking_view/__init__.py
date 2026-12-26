"""Tracking statistics of drive commands against irregular actuator samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="drive_tracking_view",
    summary="Accumulate per-drive tracking error, overshoot and arrival from asynchronous command and sample streams.",
    reference=("DriveEvents", "CommandStats", "TrackingState", "TrackingView", "drive_tracking_view"),
    kernel=("build", "BINDING", "CommandStats", "TrackingState", "TrackingView", "emit", "TrackingKernel", "bind",
            "unpack"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
