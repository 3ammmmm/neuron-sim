"""Thermal inlet ports. Material curves are model constants."""

from neuron_sim.types import Binding

STAGES = ()
_PARTICLES = ('particle_position', 'particle_velocity', 'particle_mass', 'volume', 'material',
              'particle_valid', 'deformation_gradient', 'affine', 'history')
_STATE = _PARTICLES + ('particle_temperature', 'specific_enthalpy', 'particle_energy',
                       'remaining_mass', 'remaining_enthalpy', 'cursor', 'generation', 'stock_material')
_INPUT = ('mass_rate',) + tuple('initial_' + name for name in _PARTICLES) + (
    'samples', 'inlet_temperature', 'source_generation', 'arrival_start', 'arrival_stop', 'dt', 'reset')
_FLUX = ('entry_inlet', 'count', 'supplied_mass', 'supplied_enthalpy', 'released_mass',
         'released_enthalpy', 'discarded_mass', 'discarded_enthalpy', 'momentum')
BINDING = Binding('mpm_thermal_inlet', _STATE + _INPUT, _STATE + _FLUX)
