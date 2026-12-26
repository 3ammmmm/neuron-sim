"""Indexed reset of selected environments as one transaction over state, caches and optional history."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="indexed_reset_step",
    summary="Indexed reset of selected environments: the last request per row wins and one complete row is published.",
    reference=("BINDING", "ResetResult", "indexed_reset_step"),
    kernel=("build", "BINDING", "ResetResult", "emit", "indexed_reset_step"),
    static=("STAGES", "STATE", "DIAGNOSTICS", "FIXED", "KEYFRAME", "DERIVED", "FIELDS", "REQUEST", "RECEIPT",
            "EMPTY_STEP", "binding", "BINDING"),
    host=(),
    device_entry="indexed_reset_step",
    status="chip",
    internal=True,
)
