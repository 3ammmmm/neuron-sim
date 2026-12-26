from dataclasses import fields

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.linesearch.solver_linesearch.reference import linesearch
from tests.solver.linesearch.test_solver_linesearch import curvature_problem


@pytest.mark.parametrize('direction', [pytest.param(1e-9, id='small'), pytest.param(1, id='ordinary')])
def test_positive_curvature(direction):
    model, data, ctx = curvature_problem(direction)
    np.testing.assert_array_equal(data.efc_active, [[True]])
    mass, jacobian, weight = data.M.item(), data.efc_J.item(), data.efc_D.item()
    hessian = mass + weight * jacobian**2
    curvature = hessian * ctx.search.item()**2
    if direction == 1e-9:
        assert 0 < curvature < mujoco.mjMINVAL
    else:
        assert curvature > mujoco.mjMINVAL

    optimum = (data.qfrc_smooth.item() + weight * jacobian * data.efc_aref.item()) / hessian
    result = linesearch(model, data, ctx)
    assert_fields({'qacc': result.qacc}, {'qacc': [[optimum]]}, 'solve_newton@training', dtype=np.float32)


def test_zero_direction():
    model, data, ctx = curvature_problem(0)
    previous = {field.name: getattr(ctx, field.name).copy() for field in fields(ctx)}
    previous['prev_cost'] = previous['cost']
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        result = linesearch(model, data, ctx)
    for name, expected in previous.items():
        actual = getattr(result, name)
        assert np.isfinite(actual).all(), name
        np.testing.assert_array_equal(actual, expected, err_msg=name)
