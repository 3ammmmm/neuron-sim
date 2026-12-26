"""Check the shared line-search scorer on the first humanoid Newton direction."""

from dataclasses import replace

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.linesearch_derivative_sum.reference import linesearch_derivative_sum
from neuron_sim.solver.linesearch.solver_linesearch.reference import _prepare
from neuron_sim.primitives.support.reference import mul_m
from neuron_sim.types import ConstraintType
from tests.solver.linesearch.test_search_mass_derivatives_behaviour_2 import first_step as first_step


@pytest.fixture(scope='module')
def candidate(first_step):
    model, rows, ctx, _, direction, mass_linear, mass_bend = first_step
    evaluate, _ = _prepare(model, rows, replace(ctx, search=direction), mul_m(model, rows, direction),
                           np.einsum('erv,ev->er', rows.efc_J, direction))
    slots = rows.efc_active[0]
    jac = rows.efc_J[0, slots].astype(np.float64)
    rate = jac @ direction[0]
    start = jac @ ctx.qacc[0] - rows.efc_aref[0, slots]
    weight = rows.efc_D[0, slots]
    kind = rows.efc_type[0, slots]
    limit = kind == ConstraintType.LIMIT_JOINT
    contact = kind == ConstraintType.CONTACT_PYRAMIDAL
    assert limit.any() and contact.any() and (limit | contact).all()

    def score(step, include_contact=True):
        point = evaluate(np.full_like(ctx.cost, step))
        residual = start + step * rate
        families = []
        for family in (limit, contact):
            active = family & (residual < 0)
            families.append((weight[active] @ (residual[active] * rate[active]),
                             weight[active] @ rate[active]**2))
        slopes, bends = np.array(families).T
        total = linesearch_derivative_sum(np.array([mass_linear + step * mass_bend]), np.array([mass_bend]),
                                          slopes[None], bends[None], np.array([[True, include_contact]]))
        return point, total

    return score


def _check(actual, expected):
    testing.assert_fields({'solver_cost': actual}, {'solver_cost': expected},
                          'solve_newton@training', 'humanoid', actual.dtype)


@pytest.mark.parametrize('step', [0., 0.3125, 0.5])
def test_candidate_derivatives(candidate, step):
    point, (slope, bend) = candidate(step)
    _check(point.deriv_0, slope)
    _check(point.deriv_1, bend)


def test_wrong_candidate_and_missing_contact(candidate):
    zero, _ = candidate(0.)
    point, (slope, _) = candidate(0.3125)
    _, (without_contact, _) = candidate(0.3125, include_contact=False)
    with pytest.raises(AssertionError, match='solver_cost:'):
        _check(zero.deriv_0, slope)
    with pytest.raises(AssertionError, match='solver_cost:'):
        _check(point.deriv_0, without_contact)
