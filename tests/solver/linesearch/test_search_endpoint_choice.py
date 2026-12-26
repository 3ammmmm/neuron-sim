import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.search_endpoint_choice import search_endpoint_choice
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import mul_m
from tests.solver.linesearch.test_solver_linesearch import scalar_problem


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('trial', [[1], [3], [1, 3], [3, 1]], ids=['left', 'right', 'mixed', 'permuted'])
def test_endpoint_sources(dtype, trial):
    """Along qacc=alpha the scalar objective is ((alpha-4)**2 + alpha**2)/2."""
    model, data, ctx = scalar_problem([0] * len(trial), [4] * len(trial), dtype, equality=True)
    evaluate, _ = _prepare(model, data, ctx, mul_m(model, data, ctx.search),
                           np.einsum('erv,ev->er', data.efc_J, ctx.search))
    pl = evaluate(np.zeros_like(ctx.cost))
    pr = evaluate(np.full_like(ctx.cost, 8))
    pnew = evaluate(np.asarray(trial, dtype=dtype))
    for point in (pl, pr, pnew):
        assert point.deriv_0.dtype == dtype
        np.testing.assert_array_equal(point.deriv_0, 2 * point.alpha - 4)

    left, right = search_endpoint_choice(pl, pr, pnew)
    expected = [(2, 1) if 2 * alpha - 4 < 0 else (0, 2) for alpha in trial]
    expected_left, expected_right = zip(*expected, strict=True)
    assert_fields({'left': left, 'right': right}, {'left': expected_left, 'right': expected_right},
                  'search_endpoint_choice')
