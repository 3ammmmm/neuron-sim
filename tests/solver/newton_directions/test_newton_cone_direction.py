# Copyright 2021 DeepMind Technologies Limited
# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Replay the accepted cone curvature and the gradient at one endpoint, then solve the Newton direction."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.solver.newton.newton_commit_point.reference import newton_commit_point
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_generalized_gradient import newton_generalized_gradient
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.primitives.test_chol import _assert_close
from tests.solver.linesearch.test_newton_accepted_cone_curvature_reference import c_force
from tests.solver.core.test_newton_cone_cross_term import rebuild_cone


def reference(mjm, source, qacc):
    """Differentiate D/4 * (norm(friction * tangent) - normal)**2 in the cone zone."""
    jac = source.efc_J.reshape(3, mjm.nv)
    residual = jac @ qacc - source.efc_aref
    force = c_force(mjm, source, residual)
    friction = source.contact.friction[0, :2]
    tangent = friction * residual[1:]
    radius = np.linalg.norm(tangent)
    slope = friction * tangent / radius
    gap_grad = np.r_[-1., slope]
    cone = np.outer(gap_grad, gap_grad)
    cone[1:, 1:] += (1 - residual[0] / radius) * (np.diag(friction**2) - np.outer(slope, slope))
    cone *= source.efc_D[0] / 2
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    grad = mass @ qacc - source.qfrc_smooth - jac.T @ force
    return np.linalg.solve(mass + jac.T @ cone @ jac, -grad)[None]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('trials,accepted,stale', [
    ((.75, 1.25), 0, 'gradient'), ((0., .25, 1.125), 1, 'curvature'),
], ids=['last-gradient', 'last-curvature'])
def test_cone_direction(dtype, trials, accepted, stale):
    mjm, source, model, data, base = rebuild_cone(dtype)
    search = np.array([[0, -4, 0, 0, 0, 0]], dtype=dtype)
    row_rate = (data.efc_J @ search[..., None])[..., 0]

    def rebuild(step):
        alpha = np.array([step], dtype=dtype)
        point = newton_commit_point(model, data, data.qacc, search, alpha)
        grad = newton_generalized_gradient(model, data, point.qacc, point.efc_force).grad
        jar = trial_row_residual(base.Jaref, row_rate, alpha, data.efc_active)
        ctx = update_constraint(model, data, replace(base, Jaref=jar))
        return mass_elliptic(model, data, ctx), grad

    step = trials[accepted]
    expected = reference(mjm, source, source.qacc + step * search[0])
    curvature, grad = rebuild(step)
    direction = newton_direction(curvature, grad)
    assert direction.dtype == dtype
    _assert_close(direction, expected)

    last_curvature, last_grad = rebuild(trials[-1])
    mixed = newton_direction(curvature, last_grad) if stale == 'gradient' else newton_direction(last_curvature, grad)
    with pytest.raises(AssertionError, match='solve_m_residual: .* > '):
        _assert_close(mixed, expected)
