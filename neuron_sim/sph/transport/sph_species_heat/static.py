"""Shared ports for a conservative SPH species and heat step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_species_heat',
    ('pos', 'mass', 'density', 'concentration', 'specific_heat', 'temperature', 'conductivity',
     'smoothing_length', 'diffusivity', 'dt', 'valid', 'pair', 'pair_valid', 'fixed', 'commit'),
    ('concentration', 'inventory', 'heat_capacity', 'temperature', 'enthalpy', 'pair_exchange',
     'exchange', 'pair_carried_heat', 'carried_heat', 'pair_heat', 'heat', 'fixed_heat',
     'thermal_valid', 'committed'),
)
