"""Tensor ports for the two soft stops on an ordered cable."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cable_slider_stop',
    ('position', 'velocity', 'arc_length', 'slider_velocity', 'mass', 'inv_mass', 'travel',
     'stiffness', 'damping', 'dt', 'history', 'fixed'),
    ('position', 'velocity', 'arc_length', 'slider_velocity', 'compression', 'closing_speed',
     'force', 'slider_force', 'node_force', 'support_reaction', 'dissipation', 'history', 'released'),
)
