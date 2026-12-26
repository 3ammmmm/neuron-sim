import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta
from neuron_sim.solver.linesearch.ls_equality_derivatives import ls_equality_derivatives
from neuron_sim.solver.core.solver_common.reference import init_context
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('jv,expected', [(-2, [-12, -6, 6]), (2, [12, 18, 30])], ids=['forward', 'reverse'])
def test_trial_points(dtype, jv, expected):
    """The two row quadratics expand to 6 ± 12*alpha + 6*alpha²."""
    alpha = np.array([0, 0.5, 1.5], dtype=dtype)
    slope, curvature = ls_equality_derivatives(dtype(2), dtype(jv), dtype(3), alpha)
    np.testing.assert_array_equal(slope, np.array(expected, dtype=dtype), strict=True)
    np.testing.assert_array_equal(curvature, np.full_like(alpha, 12), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_orthogonal(dtype):
    jv = np.array([1, 2], dtype=dtype) @ np.array([-2, 1], dtype=dtype)
    slope, curvature = ls_equality_derivatives(dtype(3), jv, dtype(2), dtype(-0.5))
    for derivative in (slope, curvature):
        np.testing.assert_array_equal(derivative, dtype(0), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_small_positive_curvature(dtype):
    jv = dtype(1e-9)
    expected = dtype(float(jv)**2)
    assert 0 < expected < mujoco.mjMINVAL
    slope, curvature = ls_equality_derivatives(dtype(0), jv, dtype(1), dtype(-1))
    np.testing.assert_array_equal(curvature, expected, strict=True)
    np.testing.assert_array_equal(slope, -expected, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_delta_from_trial_derivatives(dtype):
    model, data, ctx = scalar_problem([2, -1], [0, 0], dtype, equality=True)
    data = data.replace(efc_D=np.array([[3], [2]], dtype=dtype))
    search = np.array([[-2], [4]], dtype=dtype)
    alpha = np.array([[0.5], [-0.25]], dtype=dtype)
    jv = np.einsum('erv,ev->er', data.efc_J, search)
    end = init_context(model, data, ctx.qacc + alpha * search)
    slope, curvature = ls_equality_derivatives(ctx.Jaref, jv, data.efc_D, alpha)
    assert_fields({'efc_force': -slope / jv}, {'efc_force': end.efc_force}, 'solve_newton@training', dtype=dtype)
    reconstructed = alpha * slope - 0.5 * alpha**2 * curvature
    delta = equality_search_delta(ctx.Jaref, jv, data.efc_D, alpha)
    np.testing.assert_array_equal(reconstructed, delta, strict=True)
