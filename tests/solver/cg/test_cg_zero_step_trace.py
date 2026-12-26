"""Observe scheduled CG calls separately from lane selection and state changes."""

from copy import copy
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.scenarios.test_cg_stop_fixture import DISABLED, build
from tests.solver.core.test_cg_zero_step_row_force import MODEL, c_point


def friction_batch():
    mjm = testing.model(MODEL)
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.opt.disableflags |= DISABLED
    mjm.opt.gravity[:] = 0
    mjm.opt.ls_iterations = 0
    sources = [mujoco.MjData(mjm) for _ in range(2)]
    for source, accel in zip(sources, (0.03, 0.1), strict=True):
        source.qfrc_applied[0] = mjm.body_mass[1] * accel
    return mjm, testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_fwdVelocity',
                               'mj_fwdActuation', 'mj_fwdAcceleration')


def trace(model, data):
    iteration, select, search = solve_cg.iteration, solve_cg._select, solve_cg.linesearch_result
    calls, selections, steps = [], [], []

    def observe_search(*args):
        result = search(*args)
        steps.append(result[1].copy())
        return result

    def observe_iteration(model, data, current):
        candidate = iteration(model, data, current)
        calls.append((current, candidate))
        return candidate

    def observe_selection(done, current, candidate):
        committed = select(done, current, candidate)
        selections.append((~done.copy(), committed))
        assert calls[-1][0] is current and calls[-1][1] is candidate
        return committed

    with (patch.object(solve_cg, 'iteration', observe_iteration),
          patch.object(solve_cg, 'linesearch_result', observe_search),
          patch.object(solve_cg, '_select', observe_selection)):
        result = solve_cg.run(model, data)
    return result, list(zip(calls, steps, selections, strict=True))


@pytest.mark.parametrize('mode', ['training', 'validation'])
@pytest.mark.parametrize('name,dtype', [(MODEL, np.float32), (MODEL, np.float64), ('constraints', np.float64)])
def test_commit_trace(name, dtype, mode):
    if name == MODEL:
        mjm, inputs = friction_batch()
    else:
        batch = build()
        mjm, inputs = batch.model, batch.inputs
    mjm.opt.iterations, mjm.opt.tolerance = (8, 0) if mode == 'training' else (100, 1e-8)
    reference_model = loader.put_model(mjm)
    model = reference_model.cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    result, rounds = trace(model, data)
    if mode == 'training':
        assert len(rounds) == model.opt.iterations
    else:
        assert 0 < len(rounds) <= model.opt.iterations

    (start, _), first_alpha, (first_active, first_commit) = rounds[0]
    np.testing.assert_array_equal(start.qacc, data.qacc_smooth)
    assert first_active.all()
    segment = f'solve_cg@{mode}'
    one_round = copy(mjm)
    one_round.opt.iterations = 1
    first_ref = loader.put_data(one_round, testing.staged(one_round, inputs, 'mj_fwdConstraint'), reference_model)
    testing.assert_fields({'qacc': first_commit.qacc, 'efc_force': first_commit.efc_force},
                          {'qacc': first_ref.qacc, 'efc_force': first_ref.efc_force}, segment, name, dtype)
    if name == MODEL:
        assert first_alpha[0] == 0 and first_alpha[1] > 0
        for field in ('qacc', 'efc_force'):
            before, after = getattr(start, field), getattr(first_commit, field)
            np.testing.assert_array_equal(before[0], after[0])
            assert np.any(before[1] != after[1]), field
    else:
        assert (first_alpha > 0).all()

    previous = start
    rejected = np.zeros_like(first_active)
    for (current, candidate), alpha, (active, committed) in rounds:
        assert current is previous
        np.testing.assert_array_equal(candidate.alpha, alpha)
        if mode == 'validation':
            assert not (active & rejected).any()
            rejected |= active & (alpha == 0)
        advance = active & (alpha != 0)
        np.testing.assert_array_equal(committed.solver_niter, current.solver_niter + advance)
        for field in ('qacc', 'efc_force'):
            expected = np.where(advance[:, None], getattr(candidate, field), getattr(current, field))
            np.testing.assert_array_equal(getattr(committed, field), expected, err_msg=field)
        previous = committed

    fields = ('qacc', 'efc_force', 'qfrc_constraint', 'solver_niter')
    testing.assert_fields({key: getattr(result, key) for key in fields},
                          {key: getattr(previous, key) for key in fields}, segment, name, dtype)
    for lane, source in enumerate(inputs):
        ref = c_point(mjm, source, reference_model, previous.qacc[lane])
        testing.assert_fields({'efc_force': result.efc_force[lane]}, {'efc_force': ref.efc_force[0]},
                              segment, name, dtype)
