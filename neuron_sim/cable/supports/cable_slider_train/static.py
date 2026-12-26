"""Standalone tensor ports for one directed cable per environment."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cable_slider_train',
    ('node_position', 'node_velocity', 'slider_id', 'arc_length', 'relative_speed', 'mass',
     'min_spacing', 'dt', 'iterations', 'fixed', 'node_fixed', 'external_force'),
    ('slider_id', 'arc_length', 'relative_speed', 'segment', 'fraction', 'position', 'velocity',
     'pair_impulse', 'constraint_impulse', 'node_impulse', 'at_endpoint', 'active_count',
     'infeasible', 'order_rejected', 'spacing_error'),
)
