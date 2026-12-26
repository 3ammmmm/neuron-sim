"""Simultaneous shape recovery for overlapping particle clusters."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_overlap_clusters",
    summary="Mass-weighted fits of shared particle clusters with simultaneous XPBD projection of blended goals.",
    reference=("OverlapStep", "pbd_overlap_clusters"),
    kernel=("build", "OverlapStep", "BINDING", "emit", "pack", "pbd_overlap_clusters"),
    static=(),
    host=(),
    device_entry="pbd_overlap_clusters",
    status="simulator",
    internal=False,
)
