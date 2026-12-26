# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: isolate the post-PrimalSearch update.
"""Replay supplied decisions, not the search. Force-difference witness."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.solver.core.solver_common.reference import update_constraint
from neuron_sim.solver.linesearch.trial_row_residual.reference import trial_row_residual
from tests.solver.core.test_newton_cone_cross_term import DIRECTIONS, JAREF, rebuild_cone


def c_force(mjm, source, residual):
    tangent = np.linalg.norm(source.contact.friction[0, :2] * residual[1:])
    assert source.contact.mu[0] == 1 and tangent - abs(residual[0]) > 1
    mujoco.mj_constraintUpdate(mjm, source, residual, None)
    np.testing.assert_array_equal(source.efc_state, mujoco.mjtConstraintState.mjCNSTRSTATE_CONE.value)
    return source.efc_force.copy()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('trials,accepted', [((0.5, 1.25), 0.5), ((0.25, 1.125), 1.125)],
                         ids=['reject-last', 'accept-last'])
def test_accepted_cone_curvature(dtype, trials, accepted):
    mjm, source, model, data, base = rebuild_cone(dtype)
    row_rate = np.array([0., -4., 0.])
    rows = [np.asarray(JAREF) + alpha * row_rate for alpha in trials]
    offset = 0.5 * np.asarray(DIRECTIONS[0])
    normal_changes = [c_force(mjm, source, row + offset)[0] - c_force(mjm, source, row - offset)[0] for row in rows]
    assert normal_changes[0] > 0 > normal_changes[1]
    reference = rows[trials.index(accepted)]

    jar = trial_row_residual(base.Jaref, row_rate[None].astype(dtype), np.array([accepted], dtype), data.efc_active)
    ctx = update_constraint(model, data, replace(base, Jaref=jar))
    assert_fields({'efc_force': ctx.efc_force}, {'efc_force': c_force(mjm, source, reference)[None]},
                  'solve_newton@training', dtype=dtype)
    for direction in DIRECTIONS:
        tangent = np.asarray(direction, dtype=dtype)
        response = -ctx.h[0, 0, :3, :3] @ tangent
        errors = []
        for step in (1/2, 1/4, 1/8, 1/16, 1/32):
            forces = []
            for offset in (-step, step):
                want = c_force(mjm, source, reference + offset * tangent.astype(np.float64))
                sample = update_constraint(model, data, replace(ctx, Jaref=jar + offset * tangent))
                assert_fields({'efc_force': sample.efc_force}, {'efc_force': want[None]},
                              'solve_newton@training', dtype=dtype)
                forces.append(want)
            slope = (forces[1] - forces[0]) / (2 * step)
            assert slope[0] * response[0] > 0
            errors.append(np.abs(slope - response))
        errors = np.asarray(errors)
        assert np.all(errors[1:] < errors[:-1] / 2), errors
