"""Binds the advance's entry state to fem_directional_expansion as the stress of Options(stress=...)."""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.fem.wiring._stress import masked, per_tet

CONSTANTS = ('reference_temperature', 'axes', 'alpha')


def run(inputs, reference_temperature, axes, alpha):
    result = ops.run(
        'fem_directional_expansion', inputs['reference'], inputs['tets'], inputs['position'], inputs['temperature'],
        per_tet(reference_temperature, inputs), per_tet(axes, inputs, (3, 3)), per_tet(alpha, inputs, (3,)),
        inputs['lame_lambda'], inputs['lame_mu'], inputs['fixed'][..., None], device=device(inputs))
    return masked(inputs, element_force=result.element_force, strain=result.mechanical_strain,
                  second_piola=result.second_piola, first_piola=result.first_piola)
