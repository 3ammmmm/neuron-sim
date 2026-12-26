import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_thermal_strain import check_stress, masked, per_tet


def test_fem_prestrain_stress():
    prestrain = ops.reference('fem_prestrain', 'directional_prestrain')(
        np.array([[1, 0, 0], [0, 1, 0]], np.float32), np.array([1.1, .9], np.float32))

    def expected(mesh, entry):
        result = ops.reference('fem_prestrain')(mesh.reference, mesh.tets, entry['position'], prestrain,
                                                per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'),
                                                entry['fixed'])
        return (*masked(entry['valid'], result.element_force, result.elastic_strain, result.second_piola,
                        result.first_piola), {})

    check_stress(ops.Use('fem_prestrain', prestrain=prestrain), expected)
