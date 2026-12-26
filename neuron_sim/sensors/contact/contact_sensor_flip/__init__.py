"""Contact normal direction for already matched geometry pairs."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_flip",
    summary="Mark the selected contacts whose geometry pair is in reverse order for each sensor.",
    reference=("flip",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
