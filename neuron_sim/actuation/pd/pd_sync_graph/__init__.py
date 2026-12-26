"""Joint synchronization through implicit relative phase and rate feedback."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pd_sync_graph",
    summary="Implicit relative phase and rate feedback over a runtime graph of scalar joints.",
    reference=("SyncResult", "step"),
    kernel=("build", "SyncResult", "BINDING", "execute_ops", "emit", "bind", "step"),
    static=(),
    host=(),
    device_entry="step",
    status="simulator",
    internal=False,
    reference_entry="step",
)
