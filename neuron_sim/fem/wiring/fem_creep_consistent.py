"""Binds the advance's entry state, creep_strain and load to fem_creep_consistent, one environment at a time.

Fixed nodes are stationary supports (prescribed velocity zero). The small-strain stress fills both
second_piola and first_piola, the elastic strain fills strain.
"""

from functools import partial

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import axes, device
from neuron_sim.fem.wiring._stress import per_env, per_tet

CONSTANTS = ('bulk', 'shear', 'mobility', 'substeps')


def run(inputs, bulk, shear, mobility, substeps):
    creep = partial(ops.run, 'fem_creep_consistent', device=device(inputs))
    moduli = [per_tet(value, inputs) for value in (bulk, shear, mobility)]
    fixed = axes(inputs['fixed'])

    def call(row, dt):
        return creep(inputs['reference'], inputs['tets'], inputs['density'][row][0], *moduli, dt, substeps,
                     inputs['position'][row], inputs['velocity'][row], inputs['nodal_load'][row],
                     inputs['creep_strain'][row], inputs['valid'][row], fixed[row])

    result = per_env(call, inputs, 'position', 'velocity', 'creep_strain', 'elastic_strain', 'stress',
                     'element_force', 'reaction')
    return dict(position=result['position'], velocity=result['velocity'], creep_strain=result['creep_strain'],
                strain=result['elastic_strain'], second_piola=result['stress'], first_piola=result['stress'],
                elastic_force=result['element_force'], reaction=result['reaction'])
