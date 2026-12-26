"""Rolling shutter pinhole projection of rigidly moving points at per-row sample times."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rolling_camera_projection",
    summary="Project body-local points through rolling shutter cameras, sampling camera and body poses per image row.",
    reference=("RollingProjection", "run"),
    kernel=("build", "BINDING", "RollingProjection", "Scene", "bind", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
