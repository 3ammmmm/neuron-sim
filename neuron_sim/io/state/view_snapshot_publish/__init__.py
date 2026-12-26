"""Coherent double-buffered publication of batched field snapshots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="view_snapshot_publish",
    summary="Publish coherent per-environment field snapshots into two alternating output slots.",
    reference=("Candidate", "ViewSnapshotPublisher"),
    kernel=("build", "BINDING", "emit", "ViewSnapshotPublisher"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
