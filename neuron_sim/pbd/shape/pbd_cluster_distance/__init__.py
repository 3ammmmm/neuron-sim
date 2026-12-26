"""Unilateral XPBD travel limits between two mass centers."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cluster_distance",
    summary="Resident XPBD projections for ordered pairs of dynamic particle clusters.",
    reference=("ClusterDistance", "pbd_cluster_distance"),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
