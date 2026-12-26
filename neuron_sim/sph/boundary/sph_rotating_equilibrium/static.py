"""Tensor ports for the rotating, well-balanced SPH step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_rotating_equilibrium',
    ('pos', 'vel', 'mass', 'valid', 'density', 'pressure', 'reference_density', 'gravity',
     'free_surface', 'smoothing_length', 'dt', 'omega', 'frame_pos', 'frame_quat', 'frame_vel'),
    ('effective_potential', 'background_pressure', 'perturbation_pressure', 'centrifugal', 'effective_gravity',
     'buoyancy_acc', 'coriolis', 'pair', 'pair_valid', 'pair_force', 'degree', 'perturbation_force',
     'acceleration', 'active', 'bad_mass', 'pos', 'vel', 'frame_pos', 'frame_quat', 'world_pos', 'world_vel'),
)
