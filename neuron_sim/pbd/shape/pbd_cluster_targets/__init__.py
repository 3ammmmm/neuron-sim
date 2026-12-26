"""Weighted rigid fits and compliant tracking of cluster material points."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cluster_targets",
    summary="Weighted rigid fits of cluster material points to targets, then ordered compliant tracking sweeps.",
    reference=("ClusterTargets", "pbd_cluster_targets"),
    kernel=("build", "ClusterTargets", "BINDING", "MASKS", "EPS", "emit", "pbd_cluster_targets"),
    static=(),
    host=(),
    device_entry="pbd_cluster_targets",
    status="simulator",
    internal=False,
)
