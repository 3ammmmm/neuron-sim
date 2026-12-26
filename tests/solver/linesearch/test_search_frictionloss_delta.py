from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_frictionloss_delta import search_frictionloss_delta
from neuron_sim.solver.core.solver_common.reference import update_constraint
from tests.solver.linesearch.test_solver_linesearch import check, scalar_problem


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('start,end,zero_step', [
    pytest.param(0.25, -0.75, False, id='quadratic'),
    pytest.param(1.5, 2.25, False, id='same_linear_side'),
    pytest.param(0.5, 1.75, False, id='inside_to_outside'),
    pytest.param(2.5, 0.25, False, id='outside_to_inside'),
    pytest.param(-2.5, 1.75, False, id='opposite_linear_sides'),
    pytest.param(2.5, -1.75, True, id='zero_step'),
])
def test_row_delta(start, end, zero_step, dtype):
    efc_D = np.array([[2, 0.5], [4096, 1024]], dtype=dtype)
    loss = np.array([[3, 1], [2048, 3072]], dtype=dtype)
    signed_bound = loss / efc_D * np.array([1, -1], dtype=dtype)
    jar = start * signed_bound
    jv = (end - start) * signed_bound
    alpha = np.array([0, 0] if zero_step else [1, 1.25], dtype=dtype)

    model, data, ctx = scalar_problem(np.zeros(jar.size), np.zeros(jar.size), np.float64)
    data = data.replace(efc_D=efc_D.astype(np.float64).reshape(-1, 1),
                        efc_frictionloss=loss.astype(np.float64).reshape(-1, 1))

    def reference(residual):
        result = update_constraint(model, data, replace(ctx, Jaref=residual.reshape(-1, 1)))
        return result.cost.reshape(jar.shape)

    origin = jar.astype(np.float64)
    expected = reference(origin + alpha.astype(np.float64)[:, None] * jv) - reference(origin)
    actual = search_frictionloss_delta(jar, jv, alpha, efc_D, loss)
    assert actual.shape == jar.shape and actual.dtype == dtype
    check(actual, expected, 'solver_cost')
    if zero_step:
        np.testing.assert_array_equal(actual, np.zeros_like(jar))
