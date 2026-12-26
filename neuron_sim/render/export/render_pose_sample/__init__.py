"""Camera-independent sampling of two committed rigid pose batches."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_pose_sample",
    summary="Sample two committed rigid pose batches in current instance order.",
    reference=("PoseFrame", "PoseSample", "render_pose_sample"),
    kernel=("build", "BINDING", "PoseSpec", "PoseSample", "bind", "emit", "render_pose_sample"),
    static=(),
    host=(),
    device_entry="render_pose_sample",
    status="simulator",
    internal=False,
)
