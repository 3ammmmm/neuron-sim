from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.cg_continue import cg_continue
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch_result
from neuron_sim.rigid.core.solve_m.reference import solve
from tests.solver.core.test_cg_initial_direction import initial_direction_case
from tests.scenarios.test_cg_stop_fixture import build
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_two_accepted_steps(dtype, order):
    batch = build(order)
    mjm = batch.model
    mjm.opt.tolerance = 1200
    mjm.opt.iterations = 1
    first = testing.staged(mjm, batch.inputs, 'mj_fwdConstraint')
    assert all(row.solver_niter[0] == 1 and row.solver.improvement[0] > 0 for row in first)
    mjm.opt.iterations = 2
    second = testing.staged(mjm, batch.inputs, 'mj_fwdConstraint')
    expected = np.array([row.solver_niter[0] == 2 for row in second])
    assert expected.sum() == 1

    mjm.opt.iterations = 8
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, batch.inputs, model, dtype)
    start = init_context(model, data, data.qacc_smooth)
    search = -solve(model, data.qLD, data.qLDiagInv, start.Ma - data.qfrc_smooth - start.qfrc_constraint)
    endpoint, alpha, delta = linesearch_result(model, data, replace(start, search=search))
    assert (alpha > 0).all() and (delta < 0).all()
    reference = loader.put_data(mjm, first, model)
    testing.assert_fields({'qacc': endpoint.qacc, 'efc_force': endpoint.efc_force},
                          {'qacc': reference.qacc, 'efc_force': reference.efc_force}, 'solve_cg@training', dtype=dtype)
    grad = endpoint.Ma - data.qfrc_smooth - endpoint.qfrc_constraint
    np.testing.assert_array_equal(cg_continue(model, data, delta, grad, 1, 'validation'), expected, strict=True)
    for completed, active in [(1, [True, True]), (7, [True, True]), (8, [False, False]), ([8, 7], [False, True])]:
        np.testing.assert_array_equal(cg_continue(model, data, delta, grad, completed, 'training'), active, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_relative_gain_with_large_offset(dtype):
    """Along (x, 8192-x), cost is (x-2)^2 + x^2 + 8192^2 and trace(M) is 6."""
    model, data, _ = initial_direction_case(dtype)
    model = replace(model, opt=replace(model.opt, tolerance=1/16))
    position = np.array([0.5, 0.75], dtype=dtype)
    start = init_context(model, data, np.column_stack((position, 8192-position)))
    search = np.tile(np.array([1, -1], dtype=dtype), (2, 1))
    endpoint, alpha, delta = linesearch_result(model, data, replace(start, search=search))
    np.testing.assert_array_equal(alpha, 1-position, strict=True)
    np.testing.assert_array_equal(delta, -2*(1-position)**2, strict=True)
    testing.assert_fields({'qacc': endpoint.qacc, 'efc_force': endpoint.efc_force},
                          {'qacc': np.array([[1., 8191.]]*2), 'efc_force': np.array([[-2.]]*2)},
                          'solve_cg@training', dtype=dtype)
    if dtype == np.float32:
        np.testing.assert_array_equal(endpoint.cost, start.cost, strict=True)
    grad = endpoint.Ma - data.qfrc_smooth - endpoint.qfrc_constraint
    np.testing.assert_array_equal(grad, np.full_like(grad, 16384), strict=True)
    np.testing.assert_array_equal(cg_continue(model, data, delta, grad, 1, 'validation'), [True, False], strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_scaled_thresholds(dtype):
    model, data, _ = scalar_problem([0]*4, [0]*4, dtype, tolerance=1, equality=True)
    mass = np.array([[4], [2], [2], [2]], dtype=dtype)
    data = data.replace(M=mass)
    grad = np.array([[4], [2], [1], [4]], dtype=dtype)
    delta = np.array([-2, -2, -4, -4], dtype=dtype)
    completed = [1, 1, 1, model.opt.iterations]
    expected = []
    for matrix, vector, change, count in zip(mass, grad, delta, completed, strict=True):
        scale = 1 / max(mujoco.mjMINVAL, float(matrix[0]))
        improvement = -float(change) * scale
        gradient = mujoco.mju_norm(vector.astype(np.float64)) * scale
        expected.append(count < model.opt.iterations and not (0 < improvement < 1 or gradient < 1))
    assert expected == [False, True, False, False]
    np.testing.assert_array_equal(cg_continue(model, data, delta, grad, completed, 'validation'), expected, strict=True)


@pytest.mark.parametrize('mode', ['validation', 'training'])
def test_before_first_search(mode):
    model, data, _ = scalar_problem([0], [2], np.float64, tolerance=1, equality=True)
    grad = np.array([[4.]])
    np.testing.assert_array_equal(cg_continue(model, data, None, grad, 0, mode), [True], strict=True)
    no_budget = replace(model, opt=replace(model.opt, iterations=0))
    np.testing.assert_array_equal(cg_continue(no_budget, data, None, grad, 0, mode), [False], strict=True)
    np.testing.assert_array_equal(cg_continue(model, data, np.zeros(1), grad, 0, mode), [mode == 'training'],
                                  strict=True)


def test_zero_tolerance_after_exact_step():
    model, data, start = scalar_problem([0], [2], np.float32, tolerance=0, equality=True)
    endpoint, alpha, delta = linesearch_result(model, data, start)
    np.testing.assert_array_equal(alpha, np.ones(1, dtype=np.float32), strict=True)
    np.testing.assert_array_equal(delta, -alpha, strict=True)
    grad = endpoint.Ma - data.qfrc_smooth - endpoint.qfrc_constraint
    np.testing.assert_array_equal(grad, np.zeros_like(grad), strict=True)
    np.testing.assert_array_equal(cg_continue(model, data, delta, grad, 1, 'validation'), [True], strict=True)
