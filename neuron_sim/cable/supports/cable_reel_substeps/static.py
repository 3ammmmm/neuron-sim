"""Batched cable ports; topology, knot times and loop counts are static."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'cable_reel_substeps',
    ('position', 'velocity', 'inv_mass', 'length', 'command', 'min_length', 'max_length', 'external_force'),
    ('length', 'actual_change', 'tension', 'work', 'reaction', 'position', 'velocity', 'no_response',
     'length_history', 'change_history', 'tension_history', 'work_history'),
)
