from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.solver.linesearch.search_friction_derivatives import search_friction_derivatives
from neuron_sim.solver.core.solver_common.reference import update_constraint
from tests.solver.linesearch.test_solver_linesearch import check, scalar_problem


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('start,direction,alpha,zone,first,second', [
    pytest.param(-2, 3, 0.75, 0, 1.5, 18, id='negative_to_quadratic'),
    pytest.param(0, -4, 0.5, -1, 12, 0, id='quadratic_to_negative'),
    pytest.param(3, -2, 0.5, 1, -6, 0, id='positive'),
])
def test_trial_derivatives(dtype, start, direction, alpha, zone, first, second):
    model, data, ctx = scalar_problem([start], [0], dtype)
    data = data.replace(efc_D=np.full_like(data.efc_D, 2), efc_frictionloss=np.full_like(data.efc_frictionloss, 3))
    jv = np.full_like(ctx.Jaref, direction)
    slope, curvature = search_friction_derivatives(ctx.Jaref, jv, alpha, data.efc_D, data.efc_frictionloss)
    assert slope.shape == curvature.shape == (1, 1)
    assert slope.dtype == curvature.dtype == dtype

    def row_force(step):
        residual = ctx.Jaref + step * jv
        assert (np.abs(residual) < 1.5).all() if zone == 0 else (zone * residual > 1.5).all()
        return update_constraint(model, data, replace(ctx, Jaref=residual)).efc_force

    delta = 1 / 16
    force = row_force(alpha)
    force_change = row_force(alpha + delta) - force
    check(-slope / jv, force, 'efc_force')
    check(-curvature * delta / jv, force_change, 'efc_force')
    np.testing.assert_array_equal(slope, first)
    np.testing.assert_array_equal(curvature, second)
