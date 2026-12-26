"""Tensor ports for a prescribed cable and its sliding masses."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cable_reel_slider',
    ('material', 'position', 'velocity', 'length', 'reel_speed', 'arc_length', 'relative_speed',
     'slider_velocity', 'mass', 'external_force', 'dt', 'fixed'),
    ('length', 'actual_change', 'active', 'released', 'segment', 'fraction', 'cable_velocity',
     'arc_length', 'relative_speed', 'next_segment', 'next_fraction', 'slider_position',
     'slider_velocity', 'stopped', 'node_impulse', 'fixed_impulse', 'support_impulse'),
)
