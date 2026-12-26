"""Standalone particle exchange ports, not public Data fields."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'mpm_sph_heat',
    ('mpm_position', 'mpm_temperature', 'mpm_mass', 'mpm_material', 'mpm_valid', 'mpm_fixed',
     'sph_position', 'sph_temperature', 'sph_capacity', 'sph_material', 'sph_valid', 'sph_fixed',
     'mpm_conductivity', 'sph_conductivity', 'knot_temperature', 'specific_heat',
     'reference_temperature', 'reference_enthalpy', 'smoothing_length', 'dt', 'substeps'),
    ('neighbor', 'pair_heat', 'mpm_heat', 'sph_heat', 'mpm_specific_enthalpy', 'mpm_temperature',
     'sph_temperature', 'mpm_fixed_heat', 'sph_fixed_heat'),
)
