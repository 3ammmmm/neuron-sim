import numpy as np

from neuron_sim import ops
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_thermal_strain import check_stress


def test_fem_thermal_creep_stress():
    mesh, _ = _case()
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    parameters = np.array([[[5, 2, .5], [4, 1.5, 1]], [[6, 3, .25], [5, 2, .5]], [[3, 1, 1], [2, .5, 2]]], np.float32)
    thresholds = np.array([272.5], np.float32)
    constants = dict(capacity=np.float32(2), thresholds=thresholds, parameters=parameters, fraction=np.float32(.5),
                     faces=faces, ambient=np.float32(280), coefficient=np.float32(.1), substeps=2, insulated=False)

    def expected(mesh, entry):
        creep = ops.reference('fem_thermal_creep')
        nnode, nface = entry['temperature'].shape[1], len(faces)
        rows = []
        for env in range(len(entry['position'])):
            row = slice(env, env + 1)
            rows.append(creep(mesh.reference, mesh.tets, entry['position'][row], entry['creep_strain'][row],
                              entry['temperature'][row], np.full((1, nnode), 2, np.float32), mesh.material_index,
                              thresholds, parameters, np.full((1, 2), .5, np.float32), faces,
                              np.full((1, nface), 280, np.float32), np.full((1, nface), .1, np.float32),
                              entry['dt'][env, 0], 2, valid=entry['valid'][row], fixed=entry['fixed'][row],
                              insulated=np.zeros((1, nface), bool)))
        history, elastic, stress, force, temperature = (
            np.concatenate([getattr(row, name) for row in rows])
            for name in ('creep_strain', 'elastic_strain', 'stress', 'element_force', 'temperature'))
        return force, elastic, stress, stress, {'creep_strain': history, 'temperature': temperature}

    _, entry, after = check_stress(ops.Use('fem_thermal_creep', **constants), expected)
    assert np.any(after['temperature'] != entry['temperature'])
