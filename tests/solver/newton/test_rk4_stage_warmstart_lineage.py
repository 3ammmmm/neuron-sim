"""RK4 history at solver entry, candidate selection and physical-step commit."""

from copy import copy
from dataclasses import dataclass
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.types import Data

XML = '''<mujoco>
  <option integrator="RK4" timestep=".03125" gravity="0 0 0"/>
  <worldbody><body>
    <joint type="slide" range="-1 1" solimplimit=".5 .5 .01" solreflimit="-1024 -16"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
  </body></worldbody>
</mujoco>'''
STATE = ('qpos', 'qvel', 'act', 'time')


@pytest.fixture(scope='module', autouse=True)
def harness():
    yield


def _scene(solver, point, enabled, nenv, dtype):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    segment = segments.get(solver)
    mjm = mjref.with_options(loader.compile_source(XML), segment.opt | segment.variants[point])
    if not enabled:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    sources = []
    for lane in range(nenv):
        source = mujoco.MjData(mjm)
        sign = (-1) ** lane
        release = lane % 4 >= 2
        source.qpos[:] = sign * (1.0078125 if release else 1.03125)
        source.qvel[:] = sign * (-.75 if release else 0.)
        source.qfrc_applied[:] = sign * (64 if release else 16)
        source.qacc_warmstart[:] = -sign * (16 + lane / 128)
        sources.append(source)
    model = loader.put_model(mjm).cast(dtype)
    return mjm, sources, model, loader.put_data(mjm, sources, model, dtype)


def _reference(mjm, source):
    """Observe C's actual four entries, then rebuild all four solves from the step origin."""
    origin = copy(source)
    entries = []

    def observe(model, data):
        entries.append((data.time, data.qpos.copy(), data.qvel.copy(), data.qacc_warmstart.copy()))

    previous = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(observe)
        mujoco.mj_step(mjm, source)
    finally:
        mujoco.set_mjcb_control(previous)
    assert not source.warning.number.any()
    stages = []
    solved = origin
    for fraction, (time, pos, vel, history) in zip((0, .5, .5, 1), entries, strict=True):
        state = copy(origin)
        if stages:
            interval = fraction * mjm.opt.timestep
            state.time += interval
            mujoco.mj_integratePos(mjm, state.qpos, solved.qvel, interval)
            state.qvel[:] += interval * solved.qacc
        assert state.time == time
        np.testing.assert_array_equal(state.qpos, pos)
        np.testing.assert_array_equal(state.qvel, vel)
        np.testing.assert_array_equal(state.qacc_warmstart, history)
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        mujoco.mj_fwdActuation(mjm, state)
        mujoco.mj_fwdAcceleration(mjm, state)
        stages.append(state)
        solved = copy(state)
        mujoco.mj_fwdConstraint(mjm, solved)
    np.testing.assert_array_equal(source.qacc_warmstart, solved.qacc)
    return stages


@dataclass
class Solve:
    entry: Data
    candidates: list[np.ndarray]
    start: np.ndarray
    exit: Data


def _trace(solver, operation):
    module = solve_cg if solver == 'solve_cg' else solve_newton
    owner = solve_cg if module is solve_cg else _solver
    run, init, context = module.run, module.init, owner.init_context
    frames = []

    def observe(model, data):
        candidates = []
        starts = []

        def candidate(model, data, acceleration):
            candidates.append(acceleration.copy())
            return context(model, data, acceleration)

        def initialize(model, data):
            with patch.object(owner, 'init_context', candidate):
                result = init(model, data)
            starts.append(result.qacc.copy())
            return result

        with patch.object(module, 'init', initialize):
            result = run(model, data)
        start, = starts
        frames.append(Solve(data, candidates, start, result))
        return result

    with patch.object(module, 'run', observe):
        final = operation()
    return frames, final


def _fields(data, states, fields, segment):
    expected = {name: np.stack([getattr(state, name) for state in states]) for name in fields}
    testing.assert_fields(vars(data), expected, segment, dtype=data.dtype)


def _check_start(frame, history, enabled, use_warm):
    smooth = frame.entry.qacc_smooth
    assert len(frame.candidates) == 1 + enabled
    np.testing.assert_array_equal(frame.candidates[0], smooth)
    if enabled:
        np.testing.assert_array_equal(frame.candidates[1], history, err_msg='warm candidate')
    np.testing.assert_array_equal(frame.start, np.where(use_warm[:, None], history, smooth), err_msg='start')


def _check_stage(mjm, states, frame, history, enabled, key, tolerances):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    entry, result = frame.entry, frame.exit
    _fields(entry, states, STATE, 'integrate_rk4')
    _fields(entry, states, ('qacc_smooth',), 'acceleration')
    _fields(entry, states, ('qacc_warmstart',), 'integrate_euler')
    for data in (entry, result):
        np.testing.assert_array_equal(data.qacc_warmstart, history, err_msg='step history')
    use_warm = np.zeros(len(states), dtype=bool)
    for lane, state in enumerate(states):
        if entry.dtype == np.float32:
            mjref.round_data_f32(state)
        active = entry.efc_active[lane].astype(bool)
        assert active.sum() == state.nefc
        if enabled and state.nefc:
            warm = mjref.solver_diagnostics(mjm, state, state.qacc_warmstart)['cost']
            smooth = mjref.solver_diagnostics(mjm, state, state.qacc_smooth)['cost']
            use_warm[lane] = warm <= smooth
        checks = metrics.check_solve(mjm, state, key, tolerances, entry.dtype.name,
                                     qacc=result.qacc[lane], efc_force=result.efc_force[lane, active],
                                     qfrc_constraint=result.qfrc_constraint[lane])
        for check in checks:
            assert check.ok, f'lane {lane}: {check.line()}'
    _check_start(frame, history, enabled, use_warm)
    return use_warm


@pytest.mark.parametrize('solver', ['solve_cg', 'solve_newton'])
@pytest.mark.parametrize('point', ['training', 'validation'])
@pytest.mark.parametrize('enabled', [True, False], ids=['warm', 'cold'])
@pytest.mark.parametrize('nenv,dtype', [(7, np.float64), (129, np.float32)])
def test_two_steps(solver, point, enabled, nenv, dtype):
    from tests.support.mujoco_reference import metrics

    mjm, sources, model, data = _scene(solver, point, enabled, nenv, dtype)
    tolerances = metrics.Tolerances.load()
    for step in range(2):
        history = data.qacc_warmstart.copy()
        stages = list(zip(*(_reference(mjm, source) for source in sources), strict=True))
        frames, data = _trace(solver, lambda initial=data: launcher.run_plan(model, initial, device='reference'))
        selected = [_check_stage(mjm, states, frame, history, enabled, f'{solver}@{point}', tolerances)
                    for states, frame in zip(stages, frames, strict=True)]
        if not step:
            assert [states[2].nefc for states in stages] == [1, 0, 1, 1]
            assert selected[0][0] == enabled
            assert not selected[1][2]
            assert selected[2][2] == enabled
        _fields(data, sources, STATE, 'integrate_rk4')
        _fields(data, sources, ('qacc',), 'forward')
        _fields(data, sources, ('qacc_warmstart',), 'integrate_euler')
        np.testing.assert_array_equal(data.qvel, frames[0].entry.qvel + dtype(mjm.opt.timestep) * data.qacc)
        np.testing.assert_array_equal(data.qacc_warmstart, frames[-1].exit.qacc, strict=True)
        assert np.all(data.qacc_warmstart != data.qacc)
        assert np.all(data.qacc_warmstart != history)


@pytest.mark.parametrize('solver', ['solve_cg', 'solve_newton'])
@pytest.mark.parametrize('fault', ['previous_stage', 'other_lane', 'weighted', 'stale'])
def test_reject_wrong_history(solver, fault):
    from tests.support.mujoco_reference import metrics

    mjm, sources, model, initial = _scene(solver, 'training', True, 7, np.float64)
    stages = list(zip(*(_reference(mjm, source) for source in sources), strict=True))
    if fault in ('weighted', 'stale'):
        wrong = np.stack([source.qacc for source in sources]) if fault == 'weighted' else initial.qacc_warmstart
        states = [_reference(mjm, source)[0] for source in sources]
    else:
        states = stages[1]
        if fault == 'previous_stage':
            previous = testing.staged(mjm, stages[0], 'mj_fwdConstraint')
            wrong = np.stack([state.qacc for state in previous])
        else:
            wrong = initial.qacc_warmstart.copy()
            wrong[[0, 1]] = wrong[[1, 0]]
    rebuilt = loader.put_data(mjm, states, model, np.float64)

    def replay(data):
        frames, _ = _trace(solver, lambda: launcher.run_segment(model, data, solver, device='reference'))
        frame, = frames
        return frame

    history = rebuilt.qacc_warmstart.copy()
    correct = replay(rebuilt)
    selected = _check_stage(mjm, states, correct, history, True, f'{solver}@training', metrics.Tolerances.load())
    corrupt = replay(rebuilt.replace(qacc_warmstart=wrong))
    assert selected[0] and corrupt.start[0, 0] != correct.start[0, 0]
    with pytest.raises(AssertionError, match='warm candidate'):
        _check_start(corrupt, history, True, selected)
