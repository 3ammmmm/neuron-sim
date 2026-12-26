"""Ragged joint views: gather and restore joint state by ordered environment and joint pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="joint_ragged_view",
    summary="Gather joint position and velocity slices by environment and joint pairs, and restore them.",
    reference=("JointRaggedView", "joint_ragged_view", "restore_joint_ragged_view"),
    kernel=("build", "BINDING", "bind", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)
