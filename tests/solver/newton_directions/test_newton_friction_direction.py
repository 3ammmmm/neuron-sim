import numpy as np
import pytest

from neuron_sim.solver.linesearch.solver_linesearch import reference as linesearch
from neuron_sim.solver.newton_directions.newton_friction_next_direction.reference import newton_friction_next_direction
from tests.primitives.test_chol import _assert_close
from tests.solver.linesearch.test_newton_linesearch_budget import observe
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


def final_bracket(problem, monkeypatch):
    bracket = linesearch._bracket
    pairs = []

    def record(evaluate, first, second, *args):
        pairs.append(sorted((first, second), key=lambda point: point.alpha.item()))
        return bracket(evaluate, first, second, *args)

    with monkeypatch.context() as patch:
        patch.setattr(linesearch, '_bracket', record)
        trace, selected, _ = observe(problem, patch)
    return *pairs[-1], selected, trace[1][2] / 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('start,smooth,accepted,last_trial', [(-8, -.5, -.25, -3.75), (-5, 5, 4, .5)],
                         ids=['linear-to-quadratic', 'quadratic-to-linear'])
def test_friction_direction(dtype, start, smooth, accepted, last_trial, monkeypatch):
    problem = scalar_problem([start], [smooth], dtype, iterations=3)
    lo, hi, alpha, last = final_bracket(problem, monkeypatch)
    assert start + alpha == accepted and start + last == last_trial
    matrix = np.array([[1., .5], [.5, 2.]])
    unit = np.ones(1, dtype=dtype)
    direction = newton_friction_next_direction(
        lo, hi, np.array([[start, 0]], dtype=dtype), np.array([[1, 0]], dtype=dtype), matrix[None].astype(dtype),
        np.array([[smooth, 3]], dtype=dtype), np.array([[1, 0]], dtype=dtype), 0 * unit, unit, unit)

    def equation(acceleration):
        slope = min(1., max(-1., acceleration))
        grad = np.array([acceleration - smooth + slope, .5 * acceleration - 3])
        return matrix + np.diag([int(abs(acceleration) < 1), 0]), grad

    hessian, grad = equation(accepted)
    stale_hessian, stale_grad = equation(last_trial)
    assert grad[0] == 0 and grad[1] != 0
    expected = np.linalg.solve(hessian, -grad)[None]
    assert direction.shape == expected.shape and direction.dtype == dtype
    _assert_close(direction, expected)
    for wrong in (np.linalg.solve(stale_hessian, -grad), np.linalg.solve(hessian, -stale_grad)):
        with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
            _assert_close(wrong[None].astype(dtype), expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bracket_decision(dtype):
    unit = np.ones(4, dtype=dtype)
    lo = linesearch.LSPoint(unit, np.array([-2, -1, -1, 1], dtype=dtype), unit, unit)
    hi = linesearch.LSPoint(2 * unit, np.array([-1, -2, -1, 0], dtype=dtype), unit, unit)
    column = unit[:, None]
    result = newton_friction_next_direction(lo, hi, 0 * column, column, 3 * column[..., None],
                                            column, 2 * column, unit, 2 * unit, 4 * unit)
    expected = np.array([[-6 / 11], [-13 / 3], [5 / 11]])
    assert result.dtype == dtype and result.shape == (4, 1)
    _assert_close(result, expected[[0, 1, 1, 2]])
