"""Tensor ports for the porous surface exchange; face topology is shared."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_fem_permeation',
    ('pos', 'vel', 'mass', 'valid', 'pressure', 'position', 'velocity', 'fixed',
     'face_valid', 'solid_pressure', 'inventory', 'permeability', 'smoothing_length', 'dt'),
    ('active', 'area', 'normal', 'wall_velocity', 'fluid_pressure', 'requested_mass',
     'transfer', 'actual_mass', 'flux', 'mass', 'inventory', 'particle_impulse',
     'inventory_impulse', 'face_force', 'node_force', 'reaction'),
)
