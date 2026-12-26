"""Batched ports; reference mesh, material arrays and time scheme are static."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_creep_consistent',
    ('position', 'velocity', 'external_force', 'creep_strain', 'valid', 'fixed', 'prescribed_velocity'),
    ('position', 'velocity', 'creep_strain', 'elastic_strain', 'stress', 'dissipation', 'element_force',
     'nodal_force', 'acceleration', 'inertia', 'reaction', 'free', 'fixed_valid'),
)
