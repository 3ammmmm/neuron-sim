import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_linear_implicit import check_written, stepped

CONSTANTS = dict(bulk=np.float32(5), shear=np.float32(2), mobility=np.float32(.5), substeps=2)


def test_fem_creep_consistent_advance():
    mesh, entry, after = stepped(advance=ops.Use('fem_creep_consistent', **CONSTANTS))
    assert not np.any(entry['creep_strain'])
    load = ops.reference('fem_mass_load')(mesh.reference, mesh.tets, entry['density'], entry['acceleration'],
                                          entry['valid'], entry['fixed'])
    creep = ops.reference('fem_creep_consistent')
    moduli = [np.full(2, CONSTANTS[name], np.float32) for name in ('bulk', 'shear', 'mobility')]
    rows = []
    for env in range(len(entry['position'])):
        row = slice(env, env + 1)
        rows.append(creep(mesh.reference, mesh.tets, entry['density'][env], *moduli, entry['dt'][env, 0], 2,
                          entry['position'][row], entry['velocity'][row], load.nodal_load[row],
                          entry['creep_strain'][row], entry['valid'][row], entry['fixed'][row][..., None]))
    result = {name: np.concatenate([getattr(row, name) for row in rows]) for name in (
        'position', 'velocity', 'creep_strain', 'elastic_strain', 'stress', 'element_force', 'reaction')}
    assert np.any(result['creep_strain'])
    check_written(after, dict(position=result['position'], velocity=result['velocity'],
                              creep_strain=result['creep_strain'], strain=result['elastic_strain'],
                              second_piola=result['stress'], first_piola=result['stress'],
                              elastic_force=result['element_force'], reaction=result['reaction']),
                  entry, kept=('internal_force',))
