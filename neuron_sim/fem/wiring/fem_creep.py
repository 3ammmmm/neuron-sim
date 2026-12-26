"""Binds the advance's entry state and creep_strain to fem_creep, one environment at a time, as the stress option.

The small-strain stress fills both second_piola and first_piola.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.fem.wiring._stress import per_env, per_tet

CONSTANTS = ('bulk', 'shear', 'mobility', 'substeps')


def run(inputs, bulk, shear, mobility, substeps):
    creep = partial(ops.run, 'fem_creep', device=device(inputs))
    moduli = [per_tet(value, inputs) for value in (bulk, shear, mobility)]

    def call(row, dt):
        return creep(inputs['reference'], inputs['tets'], inputs['position'][row], inputs['creep_strain'][row],
                     *moduli, dt, substeps, inputs['valid'][row])

    result = per_env(call, inputs, 'creep_strain', 'elastic_strain', 'stress', 'element_force')
    return dict(element_force=result['element_force'], strain=result['elastic_strain'],
                second_piola=result['stress'], first_piola=result['stress'], creep_strain=result['creep_strain'])
