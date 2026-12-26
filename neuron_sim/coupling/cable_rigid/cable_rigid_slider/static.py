"""Tensor ports for one ordered sweep of rigid sliders on a cable."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    segment='cable_rigid_slider',
    reads=('position', 'velocity', 'inv_mass', 'rest_length', 'xpos', 'xquat', 'body_velocity', 'omega',
           'body_inv_mass', 'inv_inertia', 'body_id', 'anchor', 'arc_length', 'dt', 'fixed', 'active'),
    writes=('velocity', 'body_velocity', 'omega', 'arc_length', 'segment', 'fraction', 'next_segment',
            'next_fraction', 'point', 'anchor_position', 'relative_velocity', 'relative_speed', 'stopped',
            'impulse', 'node_impulse', 'body_impulse', 'angular_impulse', 'reaction', 'body_reaction',
            'angular_reaction'),
)
