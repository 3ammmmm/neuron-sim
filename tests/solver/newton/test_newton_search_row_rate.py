# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed equality-only Newton direction.
import mujoco
import numpy as np
import pytest

from neuron_sim.solver.newton.newton_search_row_rate import newton_search_row_rate
from tests.solver.linesearch.test_search_row_slope import XML, jac_vec


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('weights, enabled', [((0, 3), (1, 0)), ((15, 3), (1, 1))],
                         ids=['zero-to-active', 'both-active'])
def test_newton_search_row_rate(dtype, weights, enabled):
    model = mujoco.MjModel.from_xml_string(XML)
    state = mujoco.MjData(model)
    state.eq_active[:] = enabled
    mujoco.mj_forward(model, state)

    rows = np.array([[1, -2, 0], [0, 1, 0.5]], dtype=dtype)
    mass = np.array([[1, -2, 0], [-2, 5, 0], [0, 0, 1]], dtype=dtype)
    grad = np.array([2, -3, 1], dtype=dtype)
    eq_D = np.array(weights, dtype=dtype)[:, None]
    actual = newton_search_row_rate(
        np.broadcast_to(mass, (2, 3, 3)), np.broadcast_to(rows[:1], (2, 1, 3)), eq_D,
        np.ones_like(eq_D, dtype=bool), np.broadcast_to(grad, (2, 3)), np.broadcast_to(rows, (2, 2, 3)),
        np.broadcast_to(np.array(enabled, dtype=bool), (2, 2)))

    assert actual.shape == (2, 2) and actual.dtype == dtype
    for rates, weight in zip(actual, weights, strict=True):
        hessian = mass.astype(np.float64) + weight * np.outer(rows[0], rows[0])
        direction = np.linalg.solve(hessian, -grad)
        expected = [row @ direction for row in rows[state.efc_id]]
        np.testing.assert_array_equal(rates[state.efc_id], expected)
        np.testing.assert_array_equal(rates[state.efc_id], jac_vec(model, state, direction))
        np.testing.assert_array_equal(rates[~np.array(enabled, dtype=bool)], 0)
    assert actual[0, 0] != actual[1, 0]
