"""Axial dry friction for maximal-coordinate TGS joints."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tgs_joint_loss",
    summary="Axial dry friction impulses and dissipated work for maximal-coordinate TGS joints.",
    reference=("JointLossTrace", "tgs_joint_loss"),
    kernel=("build", "BINDING", "JointLossTrace", "emit", "tgs_joint_loss"),
    static=(),
    host=(),
    device_entry="tgs_joint_loss",
    status="simulator",
    internal=False,
)
