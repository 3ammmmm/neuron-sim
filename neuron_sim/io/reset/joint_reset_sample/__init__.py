"""Joint reset sample: indexed reset of scalar joints from supplied uniform samples."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_reset_sample",
    summary="Reset the scalar joint positions and velocities of selected environments from uniform samples.",
    reference=("joint_reset_sample",),
    kernel=("build", "BINDING", "ResetSpec", "bind", "emit", "unpack", "joint_reset_sample"),
    static=(),
    host=(),
    device_entry="joint_reset_sample",
    status="simulator",
    internal=False,
)
