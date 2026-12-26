"""Standalone PBD batches with shared, slot-indexed distance bindings."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="pbd_batch_state",
    summary="Migrate shared XPBD distance bindings by identifier and advance the resulting batch by one step.",
    reference=("Binding", "BatchState", "BatchStep", "initialize", "reset", "migrate", "advance"),
    kernel=("build", "BatchState", "BatchStep", "BINDING", "emit", "advance", "pbd_batch_state"),
    static=(),
    host=(),
    device_entry="advance",
    status="simulator",
    internal=False,
    reference_entry="advance",
)
