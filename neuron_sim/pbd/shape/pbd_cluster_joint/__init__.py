"""Compliant anchor and direction matching between two fitted particle clusters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cluster_joint",
    summary="Coupled compliant projection that joins two fitted particle clusters at an anchor and along an axis.",
    reference=("ClusterJoint", "pbd_cluster_joint"),
    kernel=("build", "ClusterJoint", "BINDING", "EPS", "emit", "bind", "run", "pbd_cluster_joint"),
    static=(),
    host=(),
    device_entry="pbd_cluster_joint",
    status="simulator",
    internal=False,
)
