"""Acceleration-stage registration for the two sensor_touch backends."""

from neuron_sim.sensors.core.touch_sensor.static import BINDING

FAMILIES = {BINDING.segment: ('acceleration', BINDING.sensor_types)}
