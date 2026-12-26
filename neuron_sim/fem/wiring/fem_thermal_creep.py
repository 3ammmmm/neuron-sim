"""Binds the advance's entry state, creep_strain and temperature to fem_thermal_creep, one environment at a time.

The material table is indexed by the mesh's material slot; the small-strain stress fills both
second_piola and first_piola.
"""

import numpy as np

from functools import partial

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device
from neuron_sim.fem.wiring._stress import per_env, per_env_rows

CONSTANTS = ('capacity', 'thresholds', 'parameters', 'fraction', 'faces', 'ambient', 'coefficient', 'substeps',
             'insulated')


def run(inputs, capacity, thresholds, parameters, fraction, faces, ambient, coefficient, substeps, insulated):
    creep = partial(ops.run, 'fem_thermal_creep', device=device(inputs))
    dtype = inputs['position'].dtype
    faces = np.asarray(faces)
    nenv, nnode = inputs['temperature'].shape
    capacity = per_env_rows(capacity, (nenv, nnode), dtype)
    fraction = per_env_rows(fraction, (nenv, len(inputs['tets'])), dtype)
    ambient, coefficient = (per_env_rows(value, (nenv, len(faces)), dtype) for value in (ambient, coefficient))
    insulated = per_env_rows(insulated, (nenv, len(faces)))

    def call(row, dt):
        return creep(inputs['reference'], inputs['tets'], inputs['position'][row], inputs['creep_strain'][row],
                     inputs['temperature'][row], capacity[row], inputs['material_index'], thresholds,
                     np.asarray(parameters, dtype), fraction[row], faces, ambient[row], coefficient[row], dt,
                     substeps, valid=inputs['valid'][row], fixed=inputs['fixed'][row], insulated=insulated[row])

    result = per_env(call, inputs, 'creep_strain', 'elastic_strain', 'stress', 'element_force', 'temperature')
    return dict(element_force=result['element_force'], strain=result['elastic_strain'],
                second_piola=result['stress'], first_piola=result['stress'], creep_strain=result['creep_strain'],
                temperature=result['temperature'])
