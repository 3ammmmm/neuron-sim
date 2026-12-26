"""Replay the humanoid's first post-warmup constraint solve, without integrating."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION
from tests.support.cases.cases import rebuild
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments

CG = segments.get('solve_cg')


def _entry(mode, dtype):
    recipe, = (recipe for recipe in HUMANOID if recipe.solver == mujoco.mjtSolver.mjSOL_CG)
    mjm, source = rebuild(recipe)
    state = np.empty(mujoco.mj_stateSize(mjm, INTEGRATION))
    mujoco.mj_getState(mjm, source, state, INTEGRATION)
    mjm = mjref.with_options(mjm, {**CG.opt, **CG.variants[mode]})
    entry = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, entry, state.astype(dtype).astype(np.float64), INTEGRATION)
    mujoco.mj_fwdPosition(mjm, entry)
    mujoco.mj_fwdVelocity(mjm, entry)
    mujoco.mj_fwdActuation(mjm, entry)
    mujoco.mj_fwdAcceleration(mjm, entry)
    assert not entry.warning.number.any() and (entry.contact.efc_address >= 0).any()
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
        mjref.round_data_f32(entry)
    mjref.scrub(entry, CG.scrub)
    return mjm, entry


def _check_round(mjm, entry, before, after, slots, key, tols, level):
    qacc, search = before.qacc[0], before.search[0]
    alpha = after.alpha[0]
    start = dict(Ma0=before.Ma[0], Jaref0=before.Jaref[0, slots])
    line = metrics.check_line_search(mjm, entry, qacc, search, alpha, after.improvement[0],
                                     key, tols, level, model='humanoid')
    update = metrics.check_line_update(mjm, entry, qacc, search, alpha, level=level, **start,
                                       qacc=after.qacc[0], Ma=after.Ma[0], Jaref=after.Jaref[0, slots])
    direction = metrics.check_cg_direction(
        mjm, entry, qacc, search, before.grad[0], before.Mgrad[0], alpha, key, tols, level,
        model='humanoid', **start, search=after.search[0], grad=after.grad[0], Mgrad=after.Mgrad[0])
    assert line and update and direction
    failures = [check.line() for check in line + update + direction if not check.ok]
    assert not failures, '\n'.join(failures)


@pytest.mark.parametrize('mode', ['training', 'validation'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_humanoid_cg_exit(mode, dtype, monkeypatch, subtests):
    mjm, entry = _entry(mode, dtype)
    model = loader.put_model(mjm).cast(dtype)
    assert model.opt.iterations == CG.variants[mode]['iterations']
    data = loader.put_data(mjm, [entry], model, dtype)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, entry, model, layout)
    assert slots.size == entry.nefc > 0
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[0]))
    np.testing.assert_array_equal(data.efc_type[0, slots], entry.efc_type)
    np.testing.assert_array_equal(data.efc_aref[0, slots], entry.efc_aref.astype(dtype))
    np.testing.assert_array_equal(data.efc_J[0, slots], mjref.efc_J_dense(mjm, entry).astype(dtype))

    key = f'solve_cg@{mode}'
    level = np.dtype(dtype).name
    tols = metrics.Tolerances.load()
    iteration = solve_cg.iteration
    rounds = []

    def record(model, data, before):
        after = iteration(model, data, before)
        rounds.append((before, after))
        return after

    monkeypatch.setattr(solve_cg, 'iteration', record)
    result = launcher.run_segment(model, data, CG.name, device='reference')
    niter = result.solver_niter[0]
    assert 0 < niter <= len(rounds) <= model.opt.iterations
    if mode == 'training' and dtype == np.float64:
        assert niter == 8
    for number, (before, after) in enumerate(rounds[:niter], 1):
        with subtests.test(iteration=number):
            _check_round(mjm, entry, before, after, slots, key, tols, level)

    actual = {'qacc': result.qacc[0], 'efc_force': result.efc_force[0, slots],
              'qfrc_constraint': result.qfrc_constraint[0]}
    assert all(value.dtype == dtype for value in actual.values())
    checks = metrics.check_solve_outcome(mjm, entry, key, tols, level, model='humanoid', **actual)
    assert checks and all(check.ok for check in checks), [check.line() for check in checks if not check.ok]
    projected = data.efc_J[0, slots].T @ actual['efc_force']
    testing.assert_fields({'qfrc_constraint': projected}, {'qfrc_constraint': actual['qfrc_constraint']},
                          key, 'humanoid', dtype)
