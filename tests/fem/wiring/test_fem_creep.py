import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_thermal_strain import check_stress


def test_fem_creep_stress():
    constants = dict(bulk=np.float32(5), shear=np.float32(2), mobility=np.float32(.5), substeps=2)

    def expected(mesh, entry):
        creep = ops.reference('fem_creep')
        moduli = [np.full(2, constants[name], np.float32) for name in ('bulk', 'shear', 'mobility')]
        rows = [creep(mesh.reference, mesh.tets, entry['position'][env:env + 1], entry['creep_strain'][env:env + 1],
                      *moduli, entry['dt'][env, 0], 2, entry['valid'][env:env + 1])
                for env in range(len(entry['position']))]
        history, elastic, stress, force = (np.concatenate([getattr(row, name) for row in rows])
                                           for name in ('creep_strain', 'elastic_strain', 'stress', 'element_force'))
        return force, elastic, stress, stress, {'creep_strain': history}

    _, entry, after = check_stress(ops.Use('fem_creep', **constants), expected)
    assert not np.any(entry['creep_strain']) and np.any(after['creep_strain'])
