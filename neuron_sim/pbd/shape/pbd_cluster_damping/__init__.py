"""Mass-orthogonal rigid velocity projection for PBD clusters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cluster_damping",
    summary="Mass-weighted rigid velocity fitting and simultaneous cluster damping.",
    reference=("ClusterDamping", "pbd_cluster_damping"),
    kernel=("build", "ClusterDamping", "BINDING", "execute_ops", "emit", "pbd_cluster_damping"),
    static=(),
    host=(),
    device_entry="pbd_cluster_damping",
    status="simulator",
    internal=False,
)
