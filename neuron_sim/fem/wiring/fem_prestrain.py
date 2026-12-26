"""Binds the advance's entry state to fem_prestrain as the stress of Options(stress=ops.Use('fem_prestrain', ...))."""

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.fem.wiring._stress import masked, per_tet

CONSTANTS = ('prestrain',)


def run(inputs, prestrain):
    result = ops.run(
        'fem_prestrain', inputs['reference'], inputs['tets'], inputs['position'], per_tet(prestrain, inputs, (3, 3)),
        inputs['lame_lambda'], inputs['lame_mu'], inputs['fixed'], device=device(inputs))
    return masked(inputs, element_force=result.element_force, strain=result.elastic_strain,
                  second_piola=result.second_piola, first_piola=result.first_piola)
