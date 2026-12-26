"""Map ordered, matching contact records to one contact sensor's slots."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_record_slots",
    summary="Map ordered, matching contact records to the slots of one contact sensor.",
    reference=("record_slots",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="emitter",
)
