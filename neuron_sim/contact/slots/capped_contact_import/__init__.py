"""Import one capped condim group of packed contact records into its fixed slot range."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="capped_contact_import",
    summary="Keep the smallest-distance (deepest) contacts of one condim group in its capped slot range and count the overflow.",
    reference=("capped_contact_import",),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)
