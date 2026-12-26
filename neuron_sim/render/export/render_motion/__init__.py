"""Identity-based two-frame projection for packed renderer views."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="render_motion",
    summary="Two-frame screen-space motion of packed renderer instances matched by identity.",
    reference=("MotionFrame", "RenderMotion", "render_motion"),
    kernel=("build", "MotionSpec", "RenderMotion", "BINDING", "bind", "emit", "render_motion"),
    static=(),
    host=(),
    device_entry="render_motion",
    status="simulator",
    internal=False,
)
