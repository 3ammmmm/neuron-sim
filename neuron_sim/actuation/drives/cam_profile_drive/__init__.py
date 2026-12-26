"""Periodic cubic Hermite cam profiles with signed transmission of follower loads."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cam_profile_drive",
    summary="Periodic cubic Hermite cam profiles with inverse transmission of follower loads.",
    reference=("CamResult", "run"),
    kernel=("build", "BINDING", "CamResult", "CamSpec", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
