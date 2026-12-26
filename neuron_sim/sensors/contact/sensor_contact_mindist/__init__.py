"""Select the source slot of each sensor's nearest matching contact."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sensor_contact_mindist",
    summary="Select the matching contact slot with the smallest distance for each contact sensor.",
    reference=("mindist",),
    kernel=("execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
