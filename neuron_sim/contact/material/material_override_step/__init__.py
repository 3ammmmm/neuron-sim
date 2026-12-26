"""Install committed randomization material records into per-environment geometry tables."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="material_override_step",
    summary="Route committed material records to geometry tables for the current frame.",
    reference=("run",),
    kernel=("build", "emit", "run"),
    static=("STAGES", "TABLES", "BINDING"),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)
