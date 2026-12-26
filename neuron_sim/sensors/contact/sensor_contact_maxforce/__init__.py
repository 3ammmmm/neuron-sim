"""Select the source contact for a single maxforce output record."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_contact_maxforce",
    summary="Select the matching contact slot with the largest force for each contact sensor.",
    reference=("select",),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
