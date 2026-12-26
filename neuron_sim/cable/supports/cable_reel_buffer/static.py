"""Tensor ports for independent axial reel and buffer steps."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cable_reel_buffer',
    ('predicted_length', 'inv_mass', 'length', 'speed', 'min_length', 'max_length',
     'displacement', 'buffer_speed', 'mass', 'stiffness', 'damping', 'lower', 'upper', 'dt'),
    ('length', 'actual_change', 'unexecuted', 'displacement', 'buffer_speed', 'effective_length',
     'effective_change', 'tension', 'work', 'energy_change', 'stop_force', 'support_reaction',
     'support_work', 'limit', 'released', 'no_response'),
)
