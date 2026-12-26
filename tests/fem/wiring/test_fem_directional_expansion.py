import numpy as np

from neuron_sim import ops
from tests.fem.wiring.test_fem_thermal_strain import check_stress, masked, per_tet


def test_fem_directional_expansion_stress():
    alpha = np.array([1e-3, 2e-3, 0], np.float32)
    constants = dict(reference_temperature=np.float32(271), axes=np.eye(3, dtype=np.float32), alpha=alpha)

    def expected(mesh, entry):
        result = ops.reference('fem_directional_expansion')(
            mesh.reference, mesh.tets, entry['position'], entry['temperature'], np.full(2, 271, np.float32),
            np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)), np.broadcast_to(alpha, (2, 3)),
            per_tet(mesh, 'lame_lambda'), per_tet(mesh, 'lame_mu'), entry['fixed'][..., None])
        return (*masked(entry['valid'], result.element_force, result.mechanical_strain, result.second_piola,
                        result.first_piola), {})

    check_stress(ops.Use('fem_directional_expansion', **constants), expected)
