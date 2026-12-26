"""Reversible packing of batched observation fields into flat frames and groups."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="env_observation_layout",
    summary="Pack observation fields of selected environments into a flat frame with group views and restore edits.",
    reference=("FieldSpan", "GroupView", "ObservationLayout", "env_observation_layout"),
    kernel=("build", "BINDING", "RESTORE", "emit", "emit_restore", "FieldSpan", "GroupView", "ObservationLayout",
            "env_observation_layout", "run"),
    static=(),
    host=(),
    device_entry="env_observation_layout",
    status="simulator",
    internal=False,
)
