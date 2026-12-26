"""Compose endpoint orientation and world-frame reduction for matched contacts."""

from neuron_sim.ops.operator import Operator
from neuron_sim.sensors.contact.contact_sensor_flip.reference import flip
from neuron_sim.sensors.contact.contact_sensor_netforce.reference import netforce

OPERATOR = Operator(
    name="contact_netforce_oriented",
    summary="Sum the directed contact forces of matched contacts per sensor in the world frame.",
    reference=("oriented_netforce",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def oriented_netforce(sensors, contact_geom, selected, contact_frame, contact_force, geom_source=None):
    """Sum decoded wrenches' directed forces over selected [env, sensor, slot] records.

    ``geom_source`` (the model's table on decomposed meshes, else ``None``) goes to the direction bits.
    """
    reverse = flip(sensors, contact_geom, selected, geom_source=geom_source)
    return netforce(selected, reverse, contact_frame, contact_force)
