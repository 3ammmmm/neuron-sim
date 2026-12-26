# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalUpdateGrad.
"""Pre-iteration fixture based on MuJoCo 4.1.0 engine_forward.c: warmstart."""

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice


def _selected_gradient(model, data):
    warm = init_context(model, data, data.qacc_warmstart)
    smooth = init_context(model, data, data.qacc_smooth)
    use_warm = warm.cost <= smooth.cost
    start = np.where(use_warm[:, None], warm.qacc, smooth.qacc)
    rows = np.where(use_warm[:, None], warm.efc_force, smooth.efc_force)
    return use_warm, start, newton_generalized_gradient(model, data, start, rows)


def _equality_reference(data, candidate):
    """Scalar slide with one active equality: f = -D (J a - aref)."""
    assert candidate.shape[1] == 1 and np.all(data.efc_active.sum(axis=1) == 1)
    env, row = np.nonzero(data.efc_active)
    jac = data.efc_J[env, row].astype(np.float64)
    acc = candidate.astype(np.float64)
    force = -data.efc_D[env, row, None] * (jac * acc - data.efc_aref[env, row, None])
    mass_product = data.M * acc
    constraint = jac * force
    return mass_product, constraint, mass_product - data.qfrc_smooth - constraint


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('swapped', [False, True], ids=['original', 'swapped'])
def test_selected_start_gradient(dtype, swapped):
    model, data, witness = rebuild_newton_initial_choice(dtype, swapped=swapped)
    use_warm, start, result = _selected_gradient(model, data)
    np.testing.assert_array_equal(witness.use_warmstart, [not swapped, swapped])
    np.testing.assert_array_equal(use_warm, witness.use_warmstart)
    np.testing.assert_array_equal(start, witness.qacc.astype(dtype))

    warm = _equality_reference(data, data.qacc_warmstart)
    smooth = _equality_reference(data, data.qacc_smooth)
    assert np.all(warm[2] != smooth[2])
    mass, constraint, grad = (np.where(witness.use_warmstart[:, None], left, right)
                              for left, right in zip(warm, smooth, strict=True))
    testing.assert_fields({'qfrc_smooth': result.Ma}, {'qfrc_smooth': mass}, 'acceleration', dtype=dtype)
    np.testing.assert_array_equal(result.grad, grad.astype(dtype))
    testing.assert_fields({'solver_grad': result.grad, 'qfrc_constraint': result.qfrc_constraint},
                          {'solver_grad': grad, 'qfrc_constraint': constraint}, 'solve_newton@training', dtype=dtype)
