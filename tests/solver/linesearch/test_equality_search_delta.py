import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta
from tests.solver.linesearch.test_solver_linesearch import scalar_problem
from tests.support.fixtures import assert_fields


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('alpha,expected', [(0, 0), (0.5, -4.5), (2, 0), (2.5, 7.5)],
                         ids=['zero', 'descent', 'equal-after-minimum', 'ascent'])
def test_hand_values(dtype, alpha, expected):
    """Residual 2 - 2*alpha has row cost 6, 1.5, 6, 13.5 at these steps."""
    delta = equality_search_delta(dtype(2), dtype(-2), dtype(3), dtype(alpha))
    np.testing.assert_array_equal(delta, dtype(expected), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_small_step(dtype):
    alpha = dtype(np.finfo(dtype).eps / 4)
    assert dtype(1) + alpha == dtype(1)
    delta = equality_search_delta(dtype(1), dtype(1), dtype(1), alpha)
    np.testing.assert_array_equal(delta, alpha, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_endpoint_work(dtype):
    model, data, start = scalar_problem([2, -1], [0, 0], dtype, equality=True)
    data = data.replace(efc_D=np.array([[3], [2]], dtype=dtype))
    direction = np.array([[-2], [4]], dtype=dtype)
    alpha = np.array([[0.5], [-0.25]], dtype=dtype)
    jv = np.einsum('erv,ev->er', data.efc_J, direction)
    start = init_context(model, data, start.qacc)
    end = init_context(model, data, start.qacc + alpha * direction)
    for ctx, expected in ((start, [[-6.], [2.]]), (end, [[-3.], [4.]])):
        assert_fields({'efc_force': ctx.efc_force}, {'efc_force': expected}, 'solve_newton@training', dtype=dtype)

    delta = equality_search_delta(start.Jaref, jv, data.efc_D, alpha)
    np.testing.assert_array_equal(delta, np.array([[-4.5], [3]], dtype=dtype), strict=True)
    work = 0.5 * (start.efc_force + end.efc_force) * (end.Jaref - start.Jaref)
    np.testing.assert_array_equal(delta, -work, strict=True)
