"""Ordered ports for the standalone material anchor step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'pbd_cable_anchor',
    ('pbd', 'cable', 'material', 'particle', 'arc_length', 'compliance', 'constraint_valid',
     'dt', 'iterations', 'history'),
    ('pbd', 'cable', 'segment', 'weights', 'effective_inv_mass', 'initial_multiplier', 'history'),
)
