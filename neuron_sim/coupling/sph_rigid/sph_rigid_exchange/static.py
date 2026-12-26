"""Entry loads are diagnostics; only STATE is fed back to the next frame."""

from neuron_sim.types import Binding

STAGES = ()
STATE = ('pos', 'vel', 'xpos', 'xquat', 'velocity', 'omega')
BINDING = Binding(
    'sph_rigid_exchange',
    ('pos', 'vel', 'mass', 'fluid_density', 'valid', 'boundary_local', 'boundary_mass', 'boundary_valid',
     'wall_id', 'wall_body_id', 'xpos', 'xquat', 'velocity', 'omega', 'body_mass', 'inertia', 'pair',
     'pair_valid', 'smoothing_length', 'reference_density', 'pressure_coefficient', 'viscosity', 'dt',
     'fixed', 'kinematic'),
    ('boundary_pos', 'boundary_vel', 'boundary_density', 'density', 'pressure', 'pressure_force',
     'viscosity_force', 'force', 'reaction', 'body_force', 'body_torque', 'bad_mass', *STATE),
)
