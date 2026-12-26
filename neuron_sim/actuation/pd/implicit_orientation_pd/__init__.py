"""World-frame implicit orientation feedback at a single end effector."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="implicit_orientation_pd",
    summary="World-frame implicit angular feedback at one end effector with joint-space torque limits.",
    reference=("OrientationResult", "step"),
    kernel=("build", "BINDING", "OrientationResult", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="chip",
    internal=False,
    reference_entry="step",
)
