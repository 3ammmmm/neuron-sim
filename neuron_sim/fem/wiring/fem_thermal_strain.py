"""Binds the advance's entry state to fem_thermal_strain as the stress of Options(stress='fem_thermal_strain')."""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.fem.wiring._stress import masked, per_tet

CONSTANTS = ('reference_temperature', 'alpha')


def run(inputs, reference_temperature, alpha):
    result = ops.run(
        'fem_thermal_strain', inputs['reference'], inputs['tets'], inputs['position'], inputs['temperature'],
        per_tet(reference_temperature, inputs), per_tet(alpha, inputs), inputs['lame_lambda'], inputs['lame_mu'],
        inputs['fixed'], device=device(inputs))
    return masked(inputs, element_force=result.element_force, strain=result.elastic_strain,
                  second_piola=result.second_piola, first_piola=result.first_piola)
