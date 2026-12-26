"""MPM fiber-group batches: history migration, selective reset and fiber response."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="mpm_fiber_batch",
    summary="Device-side history claims, selective restore and resident fiber response.",
    reference=("build", "FiberLayout", "run"),
    kernel=("build", "migration_inputs", "migrate", "reset_inputs", "emit"),
    static=("STAGES", "FIELDS", "AXES", "IDENTITY", "HISTORY", "BINDING", "validate_axes", "group_materials"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
    pattern="segment",
)
