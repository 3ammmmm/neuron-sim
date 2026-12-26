"""Shared tensor ports for a simultaneous particle/surface heat step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'mpm_fem_surface_heat',
    reads=('mass', 'particle_temperature', 'material', 'valid', 'knot_temperature', 'specific_heat',
           'reference_temperature', 'reference_enthalpy', 'position', 'node_temperature', 'capacity',
           'faces', 'samples', 'barycentric', 'area_fraction', 'conductance', 'dt', 'env_active',
           'sample_active', 'node_fixed', 'particle_fixed'),
    writes=('active', 'sample_area', 'sample_position', 'surface_temperature', 'sample_particle_temperature',
            'sample_heat', 'particle_heat', 'node_heat', 'particle_external_heat', 'node_external_heat',
            'initial_specific_enthalpy', 'specific_enthalpy', 'particle_temperature', 'node_temperature'),
)
