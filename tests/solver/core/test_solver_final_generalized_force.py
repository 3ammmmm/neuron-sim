"""Final generalized constraint force of the reference against MuJoCo snapshots and a masked transpose product.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild


@pytest.mark.parametrize('recipe', CASES, ids=lambda recipe: recipe.label())
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_final_snapshot(recipe, dtype):
    mjm, source = rebuild(recipe)
    mujoco.mj_forward(mjm, source)
    data = loader.put_data(mjm, [source], loader.put_model(mjm), dtype=dtype)
    assert data.efc_active.sum() == source.nefc and np.any(source.efc_force)
    actual = final_generalized_force(data.efc_force, data.efc_active, data.efc_J)
    segment = 'solve_cg' if recipe.solver == mujoco.mjtSolver.mjSOL_CG else 'solve_newton'
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': source.qfrc_constraint[None]},
                          segment + '@training', recipe.xml.split('/')[0], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_dofs_and_mask(dtype):
    jac = np.broadcast_to(np.array([[2, -1, 0], [3, 1, 4], [-1, 0, 2]], dtype=dtype), (4, 3, 3))
    active = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]], dtype=bool)
    force = np.array([[2, 8, 3], [-4, 8, 3], [1, -2, -3], [3, 5, 7]], dtype=dtype)
    reference = np.zeros((4, 3))
    for env, mask in enumerate(active):
        if mask.any():
            mujoco.mju_mulMatTVec(reference[env], jac[env, mask].astype(float), force[env, mask].astype(float))
    actual = final_generalized_force(force, active, jac)
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': reference}, 'solve_cg@training', dtype=dtype)
