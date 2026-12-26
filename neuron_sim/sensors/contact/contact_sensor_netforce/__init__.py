"""Force component of MuJoCo's netforce contact sensor."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_netforce",
    summary="Sum the directed world-frame contact forces of the selected contacts for each sensor.",
    reference=("netforce",),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)
