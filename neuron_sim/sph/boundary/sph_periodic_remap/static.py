"""Shared tensor ports for periodic SPH cloud transfer."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_periodic_remap',
    ('pos', 'vel', 'mass', 'valid', 'particle_id', 'target_pos', 'target_valid',
     'origin', 'box_size', 'periodic', 'smoothing_length'),
    ('source_id', 'displacement', 'source_weight', 'source_covered', 'unallocated',
     'unallocated_mass', 'unallocated_momentum', 'committed', 'pos', 'valid', 'mass',
     'momentum', 'vel', 'neighbor_id', 'neighbor_valid', 'neighbor_displacement', 'density'),
)
