"""Shared contract for tendon and actuator velocities."""

from neuron_sim.types import Binding

BINDING = Binding(
    segment="velocity",
    reads=("qvel", "ten_J", "actuator_moment"),
    writes=("ten_velocity", "actuator_velocity"),
)
