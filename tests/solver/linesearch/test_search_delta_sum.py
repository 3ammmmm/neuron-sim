import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mass,rows,active,expected', [
    pytest.param([3, -2.5], [[], []], [[], []], [3, -2.5], id='no-rows'),
    pytest.param([1.5], [[64, -8]], [[False, False]], [1.5], id='all-inactive'),
    pytest.param([-4], [[8, -3.75]], [[True, True]], [0.25], id='partial-cancellation'),
    pytest.param([1, -1], [[-4, 64, 0.5], [-32, 4, -0.5]],
                 [[True, False, True], [False, True, True]], [-2.5, 2.5], id='opposite-signs'),
])
def test_exact_sum(dtype, mass, rows, active, expected):
    result = search_delta_sum(np.array(mass, dtype), np.array(rows, dtype), np.array(active, bool))
    np.testing.assert_array_equal(result, np.array(expected, dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_equality_step(dtype):
    model, data, ctx = scalar_problem([4, -4], [2, -2], dtype, iterations=0, equality=True)
    steps = np.array([-3, 0, 3], dtype)
    costs = []
    for step in steps:
        displacement = step * ctx.search
        mass_delta = displacement * (data.M * (ctx.qacc + displacement / 2) - data.qfrc_smooth)
        row_step = data.efc_J[:, :, 0] * displacement
        row_start = data.efc_J[:, :, 0] * ctx.qacc - data.efc_aref
        row_delta = data.efc_D * row_step * (row_start + row_step / 2)
        costs.append(search_delta_sum(mass_delta[:, 0], row_delta, data.efc_active))
    np.testing.assert_array_equal(costs, [[-9, 27], [0, 0], [27, -9]])

    selected = steps[np.argmin(costs, axis=0)]
    result = linesearch(model, data, ctx)
    np.testing.assert_array_equal((result.qacc - ctx.qacc) / ctx.search, selected[:, None], strict=True)
