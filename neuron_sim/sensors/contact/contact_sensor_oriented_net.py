"""Compose endpoint orientation and world-frame reduction on resident contact tiles."""

from neuron_sim.sensors.contact.contact_sensor_flip import kernel as _contact_sensor_flip
from neuron_sim.sensors.contact.contact_sensor_netforce import kernel as _contact_sensor_netforce
from neuron_sim.contact.slots.sensor_contact_match.kernel import execute_ops
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="contact_sensor_oriented_net",
    summary="Emit the oriented net contact force per sensor on resident contact tiles.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

__all__ = ('emit', 'execute_ops')


def emit(cx, sensors, contact_geom, selected, contact_frame, contact_force, geom_source=None):
    """Borrow pairs, membership, frames and raw wrenches; return an owned [S,3] tile.

    ``geom_source`` (the model's table on decomposed meshes, else ``None``) goes to the direction bits.
    """
    reverse = _contact_sensor_flip.emit(cx, sensors, contact_geom, selected, geom_source=geom_source)
    result = _contact_sensor_netforce.emit(cx, selected, reverse, contact_frame, contact_force)
    cx.release(reverse)
    return result
