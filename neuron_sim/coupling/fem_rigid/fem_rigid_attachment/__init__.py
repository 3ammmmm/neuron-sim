"""Compliant attachments between tetrahedral material points and rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rigid_attachment",
    summary="Compliant attachments between tetrahedral material points and rigid bodies, advancing both once.",
    reference=("FemRigidAttachment", "fem_rigid_attachment"),
    kernel=("build", "FreeMotionResult", "FemRigidAttachment", "BINDING", "emit", "AttachmentKernel",
            "fem_rigid_attachment"),
    static=(),
    host=(),
    device_entry="fem_rigid_attachment",
    status="simulator",
    internal=False,
)
