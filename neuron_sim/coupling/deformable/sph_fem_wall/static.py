"""Shared argument and result order for the SPH/FEM wall exchange."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_fem_wall',
    ('pos', 'vel', 'mass', 'valid', 'position', 'velocity', 'inv_mass', 'fixed', 'faces', 'weights',
     'surface_density', 'smoothing_length', 'reference_density', 'pressure_coefficient', 'viscosity', 'dt',
     'origin'),
    ('boundary_pos', 'boundary_vel', 'area', 'normal', 'boundary_valid', 'boundary_mass', 'increment',
     'density', 'pressure', 'pressure_force', 'viscosity_force', 'reaction', 'torque', 'node_force',
     'support_reaction', 'pos', 'vel', 'bad_mass', 'position', 'velocity'),
)
