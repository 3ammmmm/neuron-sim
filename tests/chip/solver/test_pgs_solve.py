"""Resident solver handoffs. Only motion crosses a solver boundary."""

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import step_extension
from neuron_sim.runtime.extension import step_physics_hooks
from neuron_sim.solver.pgs.pgs_solve.static import EXTENSION, HISTORY
from tests.support.cases import solver_switch as switch
from tests.solver.tgs.test_solver_switch import DT, FRAMES, MOTION, OPTIONS, _floors, _planar, _scene
from tests.solver.pgs.test_step_pgs_behaviour import _compare
from tests.support import extension_case_runner as gate
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

CAPABILITY = 'pgs_tgs_switch'
MODULE = 'tests.chip.solver.test_pgs_solve'
EXTENSIONS = {'P': EXTENSION, 'T': step_physics_hooks.tgs(**OPTIONS)}
SOLVE = ('qacc', 'qfrc_constraint')
CONTACT = ('contact_cand', 'contact_pos', 'contact_dist', 'contact_frame')
SCHEDULES = ('TTPPPP', 'PPTTTP', 'PTPTPT', 'TPTPTP', 'PPTTTT', 'TTPPPT')
equal = np.testing.assert_array_equal


def _initial(count, seed):
    state = switch.initial(count)
    pose = np.zeros((count, 7), np.float32)
    pose[:, 2] = state['qpos'][:, 1]
    pose[:, 3] = 1
    speed = np.zeros((count, 6), np.float32)
    speed[:, 2] = np.random.default_rng(seed).permutation(state['qvel'][:, 5]) / 2
    return dict(qpos=pose, qvel=speed, time=state['time'], mocap_pos=_floors(pose, (-1, -1)))


def _free(entry):
    pose = entry['qpos'].copy()
    pose[:, :3] += DT * entry['qvel'][:, :3]
    expected = dict(qpos=pose, qvel=entry['qvel'], time=entry['time'] + DT)
    return expected, {name: dict(kind='exact') for name in expected}


def _specialty(model, entry, actual):
    with harness_path():
        table = metrics.Tolerances.load()
        for env, time in enumerate(entry['time']):
            data = mujoco.MjData(model)
            data.time = time
            for name in ('qpos', 'qvel', 'mocap_pos', 'qacc_warmstart'):
                getattr(data, name)[:] = entry[name][env]
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_fwdVelocity(model, data)
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            assert data.nefc == 0
            rows = metrics.check_solve(model, data, 'solve_newton@validation', table, level='float32',
                                       **{name: actual[name][env] for name in SOLVE})
            for row in rows:
                assert row.ok, row.line()
            yield rows


def _state(motion, history):
    state = switch.initial(len(motion['time']))
    state['qpos'][:, 1] = motion['qpos'][:, 2]
    state['qpos'][:, 3] = motion['qpos'][:, 3]
    state['qpos'][:, 6] = -motion['qpos'][:, 5]
    state['qvel'][:, 1] = motion['qvel'][:, 2]
    state['qvel'][:, 5] = -motion['qvel'][:, 4]
    state['time'] = motion['time']
    if history is not None:
        state['history_id'][:, 2:] = np.where(history['pgs_contact_valid'], history['pgs_contact_id'], -1)
        state['history_impulse'][:, 2:] = history['pgs_contact_impulse'][..., 0]
    return state


def _check(inputs, before, actual, previous):
    branch = inputs['solver']
    candidates = actual['contact_cand']
    equal(candidates, inputs['source'][:, 2:])
    equal(actual['time'], before['time'] + DT)
    equal(actual['qpos'][:, [1, 4, 6]], 0)
    equal(actual['qvel'][:, [1, 3, 5]], 0)
    valid = candidates >= 0
    inputs['arm'] = np.where(valid, actual['contact_pos'][..., 0] - before['qpos'][:, :1], 0)
    inputs['gap'] = np.where(valid, actual['contact_dist'], 0)
    expected = switch.reference(inputs)
    pose, speed, impulse = _planar(branch, SimpleNamespace(**actual), before, previous)
    pose[:, 0] += DT * before['qvel'][:, 0]
    peak = max(_compare(actual['qpos'], pose, 'pose'), _compare(actual['qvel'][:, [2, 4]], speed, 'speed'),
               _compare(actual['qvel'][:, 0], before['qvel'][:, 0], 'horizontal speed'))
    state = _state(actual, actual if branch == 'P' else None)
    for name in ('qpos', 'qvel', 'history_impulse'):
        peak = max(peak, _compare(state[name], expected[name], name))
    equal(state['history_id'], expected['history_id'])
    if branch == 'P':
        equal(actual['pgs_contact_valid'], valid)
        equal(actual['pgs_contact_impulse'][..., 1:], 0)
        equal(actual['pgs_contact_impulse'][~valid], 0)
        equal(actual['pgs_contact_frame'][valid], actual['contact_frame'][valid])
        equal(actual['pgs_timestep'], DT)
        peak = max(peak, _compare(actual['pgs_contact_impulse'][..., 0], impulse, 'impulse'))
        # one frictionless row per contact slot: the slot's normal impulse / dt
        force = np.where(valid, actual['pgs_contact_impulse'][..., 0] / DT, 0)
        peak = max(peak, _compare(actual['efc_force'], force, 'efc_force'))
    else:
        # one frictionless row per contact slot: the normal impulse of the frame / dt, zero for empty slots
        assert np.all(actual['efc_force'] >= 0)
        equal(np.where(valid, 0, actual['efc_force']), 0)
        equal(actual['qacc_warmstart'], actual['qacc'])
    acceleration = np.zeros_like(before['qvel'], dtype=float)
    acceleration[:, [2, 4]] = (speed - before['qvel'][:, [2, 4]]) / DT
    peak = max(peak, _compare(actual['qfrc_constraint'], acceleration, 'qfrc_constraint'))
    if branch == 'T':
        scale = abs(before['qvel'].astype(float)) + abs(before['qvel'] + acceleration * DT)
        peak = max(peak, gate.ratio((actual['qacc'] - acceleration) * DT, gate.EPS * (scale + 1), 'delta'),
                   _compare(actual['qacc'], (actual['qvel'] - before['qvel']) / DT, 'quotient'))
    else:
        peak = max(peak, _compare(actual['qacc'], acceleration, 'qacc'))
    if not valid.any():
        equal(actual['qfrc_constraint'], 0)
        if branch == 'P':
            equal(actual['qacc'], actual['qacc_smooth'])
            equal(actual['qvel'], before['qvel'] + DT * actual['qacc_smooth'])
        else:
            # the TGS sweeps start from the free velocity, entry + DT * qacc_smooth: with no contact that is the
            # velocity it commits (qacc_smooth is zero here but for float32 rounding of the bias terms)
            equal(actual['qvel'][:, :3], before['qvel'][:, :3] + DT * actual['qacc_smooth'][:, :3])
    return float(peak)


def _trajectory(model, sims, motion, schedule):
    count = len(motion['time'])
    previous = None
    frames = []
    for index, branch in enumerate(schedule):
        sim = sims[branch]
        if not index or branch != schedule[index - 1]:
            step_extension.reset(sim)
            sim.write(**motion)
        for name, value in sim.read(*MOTION).items():
            equal(value, motion[name], err_msg=name)
        if branch == 'P':
            for name, value in step_extension.read_state(sim).items():
                equal(value, 0 if previous is None else previous[name], err_msg=name)
        else:
            assert not step_extension.read_state(sim)
        inputs = switch.step_inputs(schedule, index, _state(motion, previous))
        inputs.update(side=0, iterations=1)
        inputs['source'][:, :2] = -1
        inputs['delta_qvel'][:, 6] = 0
        velocity = motion['qvel'].copy()
        velocity[:, 2] += inputs['delta_qvel'][:, 1]
        velocity[:, 4] -= inputs['delta_qvel'][:, 5]
        planes = _floors(motion['qpos'], FRAMES[index][0])
        sim.write(qvel=velocity, mocap_pos=planes)
        before = sim.read(*MOTION, 'mocap_pos', 'qacc_warmstart')
        equal(before['qvel'], velocity)
        equal(before['mocap_pos'], planes)
        segment = EXTENSIONS[branch].binding.segment
        sample = gate.measure(sim, count, [segment])
        route = [step['segment'] for step in sample['plan']['steps']]
        tail = ['integrate_euler'] if branch == 'P' else []
        assert route[route.index('acceleration') + 1:] == [segment, 'check_state', *tail], route
        extra = (*HISTORY, 'efc_force') if branch == 'P' else ('efc_force',)
        actual = sim.read(*MOTION, *CONTACT, *SOLVE, 'qacc_smooth', 'qacc_warmstart', *extra)
        peak = _check(inputs, before, actual, previous)
        if not (actual['contact_cand'] >= 0).any():
            sample['solve_ratio'] = max(row.err / row.tol for rows in _specialty(model, before, actual) for row in rows)
        sample.update(solver=branch, max_ratio=peak,
                      entry_sha256={key: gate.digest(val) for key, val in before.items()},
                      actual_sha256={key: gate.digest(val) for key, val in actual.items()})
        frames.append((sample, inputs, before, actual, previous))
        motion = {name: actual[name] for name in MOTION}
        previous = {name: actual[name] for name in HISTORY} if branch == 'P' else None
    return frames


def _continuations(model, actual):
    """Partition the measured batch at the public handoff, never inside a step."""
    offset = 0
    paths = []
    for count in (7, 1):
        sims, allocations = {}, {}
        for branch, extension in EXTENSIONS.items():
            case = dict(source=model, nenv=count, inputs=_initial(count, 0), extensions=(extension,))
            sims[branch], allocations[branch] = gate.warm_up(case)
        while offset + count <= len(actual['time']):
            motion = {name: actual[name][offset:offset + count].copy() for name in MOTION}
            schedule = SCHEDULES[len(paths) % len(SCHEDULES)]
            frames = _trajectory(model, sims, motion, schedule)
            paths.append((offset, count, schedule, allocations, frames))
            offset += count
    assert offset == len(actual['time'])
    return paths


def _score(model, *, level, frame, entry, actual):
    for env, rows in enumerate(_specialty(model, entry, actual)):
        yield SpecialtyResult(level, frame, SOLVER, rows, env)
    _continuations(model, actual)


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(f'expected {CAPABILITY}')
    model = _scene()
    yield dict(name='pgs_to_switch', capability=capability, source=model, nenv=129, inputs=_initial(129, seed),
               extensions=(EXTENSION,), segments=[EXTENSION.binding.segment], models={}, frames=[{}],
               read_inputs=['qacc_warmstart'], outputs=[*MOTION, *SOLVE], reference=_free,
               specialty={SOLVER: SOLVE}, score=partial(_score, model))


@pytest.fixture(scope='module')
def measured():
    paths = []
    collect = _continuations

    def observe(model, actual):
        paths.append(collect(model, actual))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MODULE + '._continuations', observe)
        report = gate.run(CAPABILITY, MODULE)
    assert len(paths) == 2
    levels = dict(zip(report['levels'], paths, strict=True))
    if os.environ.get('PGS_TGS_SWITCH_EXPORT') == '1':
        output = Path('docs/chip/pgs_tgs_switch_capability.json')
        record = {level: [dict(offset=offset, nenv=count, schedule=schedule, warmup_allocations=allocations,
                               frames=[_summary(sample) for sample, *_ in frames])
                          for offset, count, schedule, allocations, frames in runs]
                  for level, runs in levels.items()}
        output.write_text(json.dumps(dict(report, continuations=record), allow_nan=False, indent=2) + '\n')
    return report, levels


def _summary(sample):
    accounting = sample['accounting']
    return dict(solver=sample['solver'], max_ratio=sample['max_ratio'], solve_ratio=sample.get('solve_ratio'),
                entry_sha256=sample['entry_sha256'], actual_sha256=sample['actual_sha256'],
                wall_seconds=sample['wall_seconds'], env_per_second=sample['env_per_second'],
                execute_seconds=sum(sample['execute_seconds']), launches=len(sample['execute_seconds']),
                segments=[step['segment'] for step in sample['plan']['steps']], totals=accounting['totals'])


@pytest.mark.parametrize('schedule', SCHEDULES)
def test_handoff(measured, schedule):
    report, levels = measured
    first = report['project_specific']['pgs_to_switch']
    assert first['scores']['ok'] and set(levels) == {'3', '4'}
    for level, paths in levels.items():
        gate.check_step(first['levels'][level]['frames'][0], 129, first['required_segments'])
        assert {item[1] for item in paths} == {1, 7}
        assert sum(item[1] for item in paths) == 129
        batches = [item for item in paths if item[2] == schedule]
        assert batches
        for _offset, count, _, allocations, frames in batches:
            assert all(min(values.values()) > 0 for values in allocations.values())
            for branch, (sample, inputs, before, actual, previous) in zip(schedule, frames, strict=True):
                gate.check_step(sample, count, [EXTENSIONS[branch].binding.segment])
                assert sample['solver'] == branch
                assert sample['max_ratio'] == _check(inputs, before, actual, previous)


@pytest.mark.parametrize('fault', ['double_integration', 'old_slot', 'missing_clock', 'stale_seed'])
def test_reject_corruption(measured, fault):
    _, levels = measured
    paths = levels['3']
    frames = next(item[-1] for item in paths if item[2] == 'PPTTTP')
    index = dict(double_integration=2, old_slot=1, missing_clock=4, stale_seed=5)[fault]
    _, inputs, before, actual, previous = frames[index]
    bad = {name: value.copy() for name, value in actual.items()}
    if fault == 'double_integration':
        bad['qpos'][:, :3] += DT * actual['qvel'][:, :3]
    elif fault == 'old_slot':
        bad['pgs_contact_id'][:] = previous['pgs_contact_id']
    elif fault == 'missing_clock':
        bad['time'][:] = before['time']
    else:
        bad['pgs_contact_impulse'][:] = frames[1][3]['pgs_contact_impulse']
    with pytest.raises(AssertionError):
        _check(inputs, before, bad, previous)
