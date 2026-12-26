"""Compliant interval constraints on mass-weighted squared gyration radii of particle clusters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_cluster_gyration",
    summary="Ordered compliant projections that keep the squared gyration radius of each particle cluster inside an interval.",
    reference=("ClusterGyration", "pbd_cluster_gyration"),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)
