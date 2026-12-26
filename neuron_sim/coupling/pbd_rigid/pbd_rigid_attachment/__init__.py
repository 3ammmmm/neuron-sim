"""Compliant attachments between material points and maximal-coordinate rigid bodies."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_rigid_attachment",
    summary="Compliant attachments between material points and maximal-coordinate rigid bodies.",
    reference=("RigidAttachment", "pbd_rigid_attachment"),
    kernel=("build", "emit", "pbd_rigid_attachment"),
    static=("RigidAttachment", "BINDING", "Spec", "bind"),
    host=(),
    device_entry="pbd_rigid_attachment",
    status="chip",
    internal=False,
)
