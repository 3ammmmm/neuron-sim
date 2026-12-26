"""Resident loaded PD, fixed-round limit PGS and Euler on the same trajectory.

Measured resident steps, checked from each actual entry.

Same-frame randomized hinge inertia and loaded PD on resident Trainium steps.
"""

import json
from copy import copy
from dataclasses import replace
from functools import partial
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.actuation.pd import step_implicit_pd
from neuron_sim.io.randomization import step_randomization
from neuron_sim.solver.pgs.pgs_solve import static as pgs_solve
from neuron_sim.solver.pgs.pgs_mixed_history.reference import MixedHistory, pgs_mixed_history
from neuron_sim.sim import Sim
from tests.support.cases.pd_pgs import check_frame, continuous_reference, pd_pgs_case, replay_frame
from tests.support.cases import pd_envelope_sequence as case
from tests.support.cases import random_pd as replay
from tests.support import extension_case_runner
from tests.support import extension_case_runner as gate
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

pytestmark = pytest.mark.chip

INTERNAL = {'predicted_qvel', 'free_qvel', 'target_vel', 'source', 'seed_impulse', 'seed_qvel', 'solved_qvel'}
EXACT = {'time', 'pgs_timestep', 'pd_last_target_velocity'}


def _scan(pd_case, entry, fields):
    dt = np.float32(pd_case.source.opt.timestep)
    free = entry['qvel'] + dt * fields['qacc_smooth']
    target = fields['efc_J'][..., 0] * entry['qvel'] + dt * fields['efc_aref']
    history = MixedHistory(*(entry[name] for name in pgs_solve.HISTORY[:6]))
    result = pgs_mixed_history(
        free, fields['qLDiagInv'][..., None], fields['efc_J'], target, fields['efc_type'], fields['efc_id'],
        np.broadcast_to(np.array([1, -1], np.int32), target.shape), fields['efc_active'],
        fields['efc_frictionloss'], np.full_like(entry['time'], dt), pd_case.source.opt.iterations, history)
    return free, target, result


def _reference(pd_case, entry):
    dt = pd_case.source.opt.timestep
    index = int(entry['time'][0] / dt)
    np.testing.assert_array_equal(entry['time'], index * dt)
    for name, value in (pd_case.drive | pd_case.actions[index]).items():
        np.testing.assert_array_equal(entry[name], value, err_msg=name)
    expected = replay_frame(pd_case, index, entry)
    _, _, scan = _scan(pd_case, entry, expected)
    extension_case_runner.compare({'pgs_impulse': scan.impulse}, {'pgs_impulse': expected['pgs_impulse']},
                                  {'pgs_impulse': dict(kind='float')}, len(entry['time']))
    expected['pgs_impulse'] = scan.impulse
    outputs = {name: value for name, value in expected.items() if name not in INTERNAL}
    rules = {name: dict(kind='exact' if value.dtype.kind != 'f' or name in EXACT else 'float')
             for name, value in outputs.items()}
    gear = pd_case.source.actuator_gear[0, 0]
    kp, kd = entry['pd_kp'].astype(float), entry['pd_kd'].astype(float)
    weight = kd + dt * kp
    matrix = 1 + dt * gear**2 * weight / pd_case.source.body_mass[1]
    rhs = kp * expected['pd_last_error'] + kd * entry['pd_target_velocity']
    rhs -= weight * gear * expected['predicted_qvel']
    rules['actuator_force'] = dict(kind='solve', matrix=matrix[..., None], rhs=rhs, rounds=1)
    return outputs, rules


def _case(pd_case):
    nenv = len(pd_case.initial['qpos'])
    drive = step_implicit_pd.extension(loader.put_model(pd_case.source))
    return dict(capability='pd_pgs', name=f'loaded_limits_{nenv}', source=pd_case.source, nenv=nenv,
                inputs={name: pd_case.initial[name] for name in ('qpos', 'qvel', 'time')},
                extensions=(drive, pgs_solve.EXTENSION), initial=pd_case.drive, frames=pd_case.actions,
                segments=(drive.binding.segment, pgs_solve.BINDING.segment), models={},
                outputs=tuple(name for name in replay_frame(pd_case, 0, pd_case.initial) if name not in INTERNAL),
                reference=lambda entry: _reference(pd_case, entry))


def _sequence():
    pd_case = pd_pgs_case()
    return replace(pd_case, actions=(*pd_case.actions, pd_case.actions[1], pd_case.actions[9]))


def cases(capability, seed):
    if capability != 'pd_pgs':
        raise ValueError(capability)
    yield _case(_sequence())


def _check(pd_case, index, entry, actual):
    expected, rules = _reference(pd_case, entry)
    nenv = len(entry['time'])
    extension_case_runner.compare(actual, expected, rules, nenv)
    free, target, scan = _scan(pd_case, entry, actual)
    dt = np.float32(pd_case.source.opt.timestep)
    gear = actual['actuator_moment'][..., 0]
    force = actual['actuator_force']
    smooth = actual['qfrc_actuator'] + entry['qfrc_applied']
    balance = dict(qfrc_actuator=gear * force, qfrc_smooth=smooth,
                   qacc_smooth=actual['qLDiagInv'] * actual['qfrc_smooth'],
                   qacc=actual['qacc_smooth'] + actual['qLDiagInv'] * actual['qfrc_constraint'])
    extension_case_runner.compare({name: actual[name] for name in balance}, balance,
                                  {name: dict(kind='float') for name in balance}, nenv)
    kp, kd = entry['pd_kp'], entry['pd_kd']
    command = kp * actual['pd_last_error'] + kd * entry['pd_target_velocity']
    predicted = (command - force) / ((kd + dt * kp) * gear) - dt * actual['qLDiagInv'] * gear * force
    solved = entry['qvel'] + dt * actual['qacc']
    extension_case_runner.compare(dict(pgs_impulse=actual['pgs_impulse'], solved_qvel=solved),
                                  dict(pgs_impulse=scan.impulse, solved_qvel=scan.qvel),
                                  {name: dict(kind='float') for name in ('pgs_impulse', 'solved_qvel')}, nenv)
    derived = dict(predicted_qvel=predicted, free_qvel=free, target_vel=target, solved_qvel=solved,
                   source=scan.source, seed_impulse=scan.seed_impulse, seed_qvel=scan.seed_qvel)
    return check_frame(pd_case, index, entry, actual | derived)


def _record(report):
    pd_case = _sequence()
    spec = _case(pd_case)
    assert report['capability'] == spec['capability'] and report['levels'] == ['3', '4']
    recorded = report['project_specific'][spec['name']]
    assert recorded['nenv'] == spec['nenv'] and recorded['device'] == 'trn'
    for level in report['levels']:
        result = recorded['levels'][level]
        assert min(result['warmup_allocations'].values()) > 0
        previous = {}
        for sample, action in zip(result['frames'], pd_case.actions, strict=True):
            extension_case_runner.check_step(sample, spec['nenv'], spec['segments'])
            route = [step['segment'] for step in sample['plan']['steps']]
            assert route[route.index('actuation'):] == [
                'actuation', 'implicit_pd_loaded_step', 'acceleration', 'pgs_solve', 'check_state', 'integrate_euler']
            for name, value in (pd_case.drive | action).items():
                assert sample['entry_sha256'][name] == extension_case_runner.digest(value)
            for name, value in pd_case.initial.items():
                digest = previous[name]['actual_sha256'] if previous else extension_case_runner.digest(value)
                assert sample['entry_sha256'][name] == digest
            previous = sample['checks']
            assert previous.keys() == set(spec['outputs'])
            for check in previous.values():
                if check['kind'] == 'exact':
                    assert check['mismatches'] == 0 and check['actual_sha256'] == check['reference_sha256']
                else:
                    assert 0 <= check['max_ratio'] <= 1
            assert 0 <= previous['actuator_force']['residual_ratio'] <= 1


@pytest.fixture(scope='module')
def trajectory():
    pd_case = _sequence()
    spec = _case(pd_case)
    original_measure = extension_case_runner.measure
    frames = []
    simulations = []

    def observe(sim, nenv, required):
        entry = sim.read(*extension_case_runner._entry_fields(spec))
        sample = original_measure(sim, nenv, required)
        simulations.append(sim)
        frames.append((entry, sim.read(*spec['outputs'])))
        return sample

    with patch.object(extension_case_runner, 'measure', observe):
        report = extension_case_runner.run('pd_pgs', __name__)
    launcher.set_recorder(None)
    _record(report)
    count = len(pd_case.actions)
    assert simulations[0] is not simulations[count]
    assert all(sim is simulations[index // count * count] for index, sim in enumerate(simulations))
    return pd_case, frames[:count], frames[count:]


@pytest.mark.parametrize('level', ['3', '4'])
def test_chip_replay(trajectory, level):
    pd_case, frames = trajectory[0], trajectory[1 if level == '3' else 2]
    peak = residual = drift = prediction = 0.
    for index, ((entry, actual), independent) in enumerate(zip(frames, continuous_reference(pd_case), strict=True)):
        for name, ratio in _check(pd_case, index, entry, actual).items():
            if name.endswith('_residual'):
                residual = max(residual, ratio)
            else:
                peak = max(peak, ratio)
                if name == 'predicted_qvel':
                    prediction = max(prediction, ratio)
            if name in actual:
                want = independent[name].astype(float)
                drift = max(drift, np.max(abs(actual[name] - want) / (extension_case_runner.EPS * (1 + abs(want)))))


def test_release_and_reentry(trajectory):
    pd_case, frames, _ = trajectory
    states = [actual for _, actual in frames]
    assert 0 < states[1]['efc_active'].sum() < len(pd_case.initial['time'])
    assert states[2]['pgs_impulse'].any()
    assert not states[5]['pgs_valid'].any()
    assert not states[5]['pgs_impulse'].any()
    np.testing.assert_array_equal(states[7]['efc_active'], states[2]['efc_active'][:, ::-1])
    before, after = pd_case.actions[-2:]
    assert (before['qfrc_applied'] * after['qfrc_applied'] < 0).all()
    for name in ('pd_target_length', 'pd_target_velocity'):
        np.testing.assert_array_equal(before[name], after[name])


@pytest.mark.parametrize('fault,index,field', [
    ('stale_load', 12, 'actuator_force'), ('stale_target', 4, 'actuator_force'),
    ('double_load', 1, 'qfrc_smooth'), ('ignore_drive', 1, 'qacc_smooth'),
    ('skip_projection', 2, 'qacc'), ('retain_impulse', 5, 'pgs_impulse'), ('no_advance', 3, 'qpos'),
])
def test_reject_fault(trajectory, fault, index, field):
    pd_case, frames, _ = trajectory
    entry, actual = frames[index]
    load = entry['qfrc_applied']
    if fault.startswith('stale'):
        actions = list(pd_case.actions)
        actions[index] = actions[index - 1]
        corrupted = replay_frame(replace(pd_case, actions=actions), index, entry)[field]
    elif fault == 'double_load':
        corrupted = actual[field] + load
    elif fault == 'ignore_drive':
        corrupted = actual['qLDiagInv'] * load
    elif fault == 'skip_projection':
        corrupted = actual['qacc_smooth']
    elif fault == 'retain_impulse':
        corrupted = frames[2][1][field]
    else:
        corrupted = entry[field]
    with pytest.raises(ValueError, match=field):
        _check(pd_case, index, entry, actual | {field: corrupted})


SEGMENT = case.schema.BINDING.segment
REQUIRED = ('actuation', SEGMENT, 'acceleration', 'integrate_euler')
LEVELS = (3, 4)
NENV = 7
TOLS = metrics.Tolerances.load().for_model('*')


def serial(values):
    assert all(value.dtype in (np.float32, np.bool_) for value in values.values())
    return {name: value.tolist() for name, value in values.items()}


def arrays(values):
    return {name: np.asarray(value, bool if name in ('pd_valid', 'pd_selected', 'pd_enabled') else np.float32)
            for name, value in values.items()}


def measure(level):
    nenv = NENV
    start, initial, frames = case.sequence(nenv)
    sim = Sim(case.SOURCE, nenv=nenv, device='trn')
    samples = []
    try:
        step_implicit_pd.enable(sim, **case.CURVES, **initial)
        sim.step()
        sim.reset()
        sim.write(**start)
        for frame in frames:
            step_implicit_pd.set_inputs(sim, pd_target_length=frame['pd_target_length'],
                                        pd_target_velocity=frame['pd_target_velocity'])
            sim.write(qfrc_applied=frame['qfrc_applied'])
            entry = sim.read(*start, *initial, *frame, *case.HISTORY, 'qacc_warmstart')
            sample = gate.measure(sim, nenv, REQUIRED)
            sample.update(entry=serial(entry), actual=serial(sim.read(*case.OUTPUTS)))
            samples.append(sample)
    finally:
        launcher.set_recorder(None)
    return dict(level=level, device='trn', nenv=nenv, source=case.SOURCE, curves=serial(case.CURVES), frames=samples)


def check_force(actual, expected):
    return gate.ratio(actual.astype(float) - expected, gate.EPS * (1 + abs(expected)), 'actuator_force')


def pd_envelope_check_frame(entry, actual):
    expected = case.replay(entry)
    rules = {name: dict(kind='exact' if name in ('pd_valid', 'pd_last_target_velocity') else 'float')
             for name in expected}
    checks = gate.compare({name: actual[name] for name in expected}, expected, rules, len(entry['time']))
    ratios = {name: row.get('max_ratio', 0.) for name, row in checks.items()}
    raw, clipped, braking, force = case.limits(entry)
    ratios['closed_form'] = check_force(actual['actuator_force'], force)

    def check_solve(model, data, env):
        rows = metrics.check_solve(model, data, 'solve_newton@validation', TOLS, level='float32',
                                   qacc=actual['qacc'][env], qfrc_constraint=actual['qfrc_constraint'][env])
        for row in rows:
            assert row.ok, row
            ratios[row.field] = max(ratios.get(row.field, 0.), row.err / row.tol)

    with harness_path():
        dynamics = case.dynamics(entry, expected['actuator_force'], check_solve)
    for name, want in dynamics.items():
        segment = 'step' if name in case.STATE else 'forward'
        ratios[name] = gate.ratio(actual[name] - want, gate.EPS * (1 + abs(want)), name)
        for column in ('float32', 'chip'):
            floor, tol = TOLS.lookup(segment, name, column)
            row = metrics.check_array(name, actual[name], want, floor, tol, np.float32)
            assert row.ok, row
            ratios[f'{segment}.{name}.{column}'] = row.err / tol
    np.testing.assert_array_equal(actual['qfrc_applied'], entry['qfrc_applied'])
    np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    np.testing.assert_array_equal(actual['pd_last_force'], actual['actuator_force'])
    limited = (raw != clipped) & (clipped == force)
    saturated = abs(force) < abs(clipped)
    moving = actual['actuator_velocity'] != 0
    counts = dict(force_limit=limited, drive=saturated & moving & ~braking, brake=saturated & braking,
                  free=(raw == force) & (raw != 0))
    return dict(ratios=ratios, counts={name: int(mask.sum()) for name, mask in counts.items()})


def validate(report, level):
    nenv = NENV
    assert (report['level'], report['device'], report['nenv']) == (level, 'trn', nenv)
    assert report['source'] == case.SOURCE and report['curves'] == serial(case.CURVES)
    start, initial, frames = case.sequence(nenv)
    previous = start | {'qacc_warmstart': np.zeros_like(start['qvel'])}
    scores = []
    for sample, frame in zip(report['frames'], frames, strict=True):
        gate.check_step(sample, nenv, REQUIRED)
        steps = sample['plan']['steps']
        names = [step['segment'] for step in steps]
        index = names.index(SEGMENT)
        assert names.count(SEGMENT) == 1 and names[index - 1:index + 2] == list(REQUIRED[:3])
        assert names.index('integrate_euler') > index
        assert [event['nenv'] for event in steps[index]['launches'] if event['kernel'] == SEGMENT] == [
            min(128, nenv - offset) for offset in range(0, nenv, 128)]
        entry, actual = arrays(sample['entry']), arrays(sample['actual'])
        for name, value in (previous | initial | frame).items():
            np.testing.assert_array_equal(entry[name], value)
        scores.append(pd_envelope_check_frame(entry, actual))
        previous = {name: actual[name] for name in (*case.STATE, *case.HISTORY, 'qacc_warmstart')}
    for name in scores[0]['counts']:
        assert sum(score['counts'][name] for score in scores) > 0, name
    speeds = np.array([sample['actual']['actuator_velocity'] for sample in report['frames']])
    assert np.all(np.ptp(speeds, axis=0) > 0)
    return scores


def record(level, directory):
    report = measure(level)
    report['scores'] = validate(report, level)
    path = directory / f'pd_envelope_l{level}.json'
    path.write_text(json.dumps(report, allow_nan=False) + '\n')
    return report


@pytest.fixture(scope='module', params=LEVELS)
def live(request, tmp_path_factory):
    return record(request.param, tmp_path_factory.mktemp('pd_envelope'))


def test_chip_trajectory(live):
    assert len(live['scores']) >= 3


@pytest.mark.parametrize('fault', ['unlimited', 'swapped', 'stationary'])
def test_reject_wrong_submission(live, fault):
    for sample in live['frames']:
        entry = arrays(sample['entry'])
        wrong = case.limits(entry, fault)[-1].astype(np.float32)
        expected = case.replay(entry)['actuator_force']
        if np.any(abs(wrong - expected) > gate.EPS * (1 + abs(expected))):
            with pytest.raises(ValueError, match='actuator_force: error/bound'):
                pd_envelope_check_frame(entry, arrays(sample['actual']) | {'actuator_force': wrong})
            return
    pytest.fail(f'{fault} did not change any submission')


SIZES = (1, 7, 128, 129)
OUTPUTS = (*replay.OUTPUTS, 'M', 'qLDiagInv', 'qfrc_applied', 'qacc_warmstart', 'qfrc_constraint')
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')


def _randomized_pd_reference(entry):
    expected, rules = replay.reference(entry)
    expected.update(M=rules['qacc']['matrix'][:, :, 0].astype(np.float32), qacc_warmstart=expected['qacc'],
                    qLDiagInv=expected['mass_response'][:, :, 0], qfrc_applied=entry['qfrc_applied'])
    rules.update(M=dict(kind='float'), qLDiagInv=dict(kind='float'), qfrc_applied=dict(kind='exact'),
                 qacc_warmstart=rules['qacc'])
    return expected, rules


def _install(model, data, entry, expected, row):
    model.body_mass[:] = expected['randomize_body_mass'][row]
    model.body_ipos[:] = expected['randomize_body_ipos'][row]
    model.body_inertia[:] = expected['randomize_body_inertia'][row].diagonal(axis1=-2, axis2=-1)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    data.time = entry['time'][row]
    for name in ('qpos', 'qvel', 'qfrc_applied', 'qacc_warmstart'):
        getattr(data, name)[:] = entry[name][row]
    data.ctrl[:] = expected['actuator_force'][row]


def _score(*, source, level, frame, entry, actual):
    replay.check_frame(entry, {name: actual[name] for name in replay.OUTPUTS})
    expected, _ = _randomized_pd_reference(entry)
    model = copy(source)
    data = mujoco.MjData(model)
    with harness_path():
        table = metrics.Tolerances.load()
        for row in range(len(entry['time'])):
            _install(model, data, entry, expected, row)
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_fwdVelocity(model, data)
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            checks = metrics.check_solve(model, data, 'solve_newton@validation', table, level='float32',
                                         qacc=actual['qacc'][row], qfrc_constraint=actual['qfrc_constraint'][row])
            yield SpecialtyResult(level, frame, SOLVER, checks, row)


def _controls(size, state):
    events = list(replay.frame_inputs(size))
    events.append(events[-1].copy())
    for index, event in enumerate(events):
        yield dict(**event, pd_target_length=state['pd_target_length'] - index / 32,
                   pd_target_velocity=state['pd_target_velocity'] + index / 64)


def _randomized_pd_case(size, seed):
    """Preview the response on a separate stream; axial inertia is angle independent."""
    source, config, state = replay.initialize(size, seed)
    randomization = step_randomization.extensions(config)
    drive = step_implicit_pd.extension(loader.put_model(source))
    inputs = {name: state[name] for name in ('qpos', 'qvel', 'time')}
    randomize_state = {name: value for name, value in state.items() if name.startswith('randomize_')}
    initial = randomize_state | {name: value for name, value in state.items() if name.startswith('pd_')}
    frames = []
    preview = Sim(source, nenv=size, dtype=np.float32, device='trn')
    step_extension.enable(preview, *randomization, **randomize_state)
    preview.write(**inputs)
    for event in _controls(size, state):
        preview.write(**{name: value for name, value in event.items() if not name.startswith('pd_')})
        preview.step()
        response = preview.read('qLDiagInv')['qLDiagInv'][:, :, None]
        frames.append(dict(**event, mass_response=response))
    extensions = (*randomization, drive)
    return dict(name=f'randomized_pd_{size}', capability='randomized_pd', source=source, nenv=size,
                extensions=extensions, initial=initial, inputs=inputs, frames=frames, read_inputs=['qacc_warmstart'],
                segments=tuple(item.binding.segment for item in extensions), models={}, outputs=OUTPUTS,
                reference=_randomized_pd_reference, specialty={SOLVER: ('qacc', 'qfrc_constraint')},
                score=partial(_score, source=source))


def randomized_pd_cases(capability, seed):
    if capability != 'randomized_pd':
        raise ValueError('expected randomized_pd')
    for size in SIZES:
        yield _randomized_pd_case(size, seed)


def _schedule(sample, size, required):
    gate.check_step(sample, size, required)
    steps = sample['plan']['steps']
    names = [step['segment'] for step in steps]
    order = [required[0], 'kinematics', required[1], 'crb', 'factor_m', 'actuation', required[2], 'acceleration']
    assert [name for name in names if name in order] == order
    batches = [min(size - start, 128) for start in range(0, size, 128)]
    for step in steps:
        if step['segment'] in required:
            assert [launch['nenv'] for launch in step['launches']] == batches


@pytest.fixture(scope='module', params=[0, 1305])
def randomized_pd_live(request):
    pd_case = _randomized_pd_case(129, request.param)
    sim, _ = gate.warm_up(pd_case)
    sim.reset()
    sim.write(**pd_case['inputs'])
    samples = []
    for frame in pd_case['frames']:
        step_implicit_pd.set_inputs(sim, **{name: value for name, value in frame.items()
                                            if name.startswith('pd_') or name == 'mass_response'})
        sim.write(**{name: value for name, value in frame.items() if name.startswith('randomize_')
                     or name == 'qfrc_applied'})
        entry = sim.read(*gate._entry_fields(pd_case))
        _schedule(gate.measure(sim, pd_case['nenv'], pd_case['segments']), pd_case['nenv'], pd_case['segments'])
        actual = sim.read(*OUTPUTS)
        samples.append((entry, actual))
    yield pd_case, sim, samples
    launcher.set_recorder(None)


@pytest.mark.parametrize('index', range(6))
def test_same_entry(randomized_pd_live, index):
    pd_case, _, samples = randomized_pd_live
    entry, actual = samples[index]
    assert entry['randomize_apply'].sum() == (44, 0, 2, 0, 2, 2)[index]
    gate.compare({'mass_response': actual['mass_response']}, {'mass_response': actual['qLDiagInv'][..., None]},
                 {'mass_response': dict(kind='float')}, pd_case['nenv'])
    results = list(pd_case['score'](level='3', frame=index, entry=entry, actual=actual))
    assert len(results) == pd_case['nenv']
    for score in results:
        assert all(row.ok for row in score.result), [row.line() for row in score.result]


@pytest.mark.parametrize('field', ['randomize_body_inertia', 'randomize_reference_inertia'])
def test_fixed_zero_regression(randomized_pd_live, field):
    _, _, samples = randomized_pd_live
    entry, actual = samples[0]
    applied = entry['randomize_apply']
    assert applied.sum() == 44 and applied[1]
    off_diagonal = actual[field][applied, 1][:, ~np.eye(3, dtype=bool)]
    assert off_diagonal.size == 264 and not off_diagonal.view(np.uint32).any()
    assert samples[1][1][field].tobytes() == actual[field].tobytes()
    faulty = {name: actual[name] for name in replay.OUTPUTS}
    faulty[field] = actual[field].copy()
    faulty[field][1, 1, 0, 1] = np.float32(-0.)
    with pytest.raises(ValueError, match=f'{field}: fixed entries changed'):
        replay.check_frame(entry, faulty)


def _c_trajectory(pd_case):
    model = copy(pd_case['source'])
    data = mujoco.MjData(model)
    state = pd_case['inputs'] | pd_case['initial'] | {'qacc_warmstart': np.zeros_like(pd_case['inputs']['qvel'])}
    for frame in pd_case['frames']:
        entry = state | frame
        expected, _ = replay.reference(entry)
        fields = (*STATE, 'qacc', 'qfrc_actuator', 'qfrc_constraint', 'actuator_force')
        physics = {name: np.empty((pd_case['nenv'], *np.shape(getattr(data, name)))) for name in fields}
        for row in range(pd_case['nenv']):
            _install(model, data, entry, expected, row)
            mujoco.mj_step(model, data)
            for name, values in physics.items():
                values[row] = getattr(data, name)
        state.update(expected | physics)
        yield physics


def test_current_and_consecutive_commits(randomized_pd_live):
    pd_case, _, samples = randomized_pd_live
    table = metrics.Tolerances.load()
    drift = {}
    peaks = np.zeros(4)
    for frame, (entry, actual), physics in zip(pd_case['frames'], samples, _c_trajectory(pd_case), strict=True):
        reference, rules = _randomized_pd_reference(entry)
        checks = gate.compare({name: actual[name] for name in reference}, reference, rules, pd_case['nenv'])
        for result in checks.values():
            peaks = np.maximum(peaks, [result.get('max_condition', 0), result.get('residual_ratio', 0),
                                       result.get('max_ratio', 0) if result['kind'] == 'solve' else 0,
                                       result.get('max_ratio', 0)])
        for name, want in physics.items():
            if name == 'actuator_force':
                floor, limit = 1., gate.EPS
            else:
                segment = 'step' if name in STATE[:3] else 'forward'
                field = 'qacc' if name == 'qacc_warmstart' else name
                floor, limit = table.lookup(segment, field, 'chip')
            ratio = np.max(metrics.scaled(actual[name], want, floor)) / limit
            assert np.isfinite(ratio), name
            drift[name] = max(drift.get(name, 0.), float(ratio))
        for name in ('randomize_body_mass', 'randomize_body_ipos', 'randomize_body_inertia'):
            changed = np.any((actual[name] != entry[name]).reshape(pd_case['nenv'], -1), axis=1)
            np.testing.assert_array_equal(changed, frame['randomize_apply'])
    for name in ('actuator_force', 'qfrc_actuator', 'mass_response'):
        assert np.unique(samples[0][1][name][[0, 127, 128]]).size == 3
    assert all(entry['randomize_apply'][127:].all() for entry, _ in samples[-2:])


@pytest.mark.parametrize('fault', ['stale', 'wrong_preview', 'unloaded'])
def test_reject_wrong_prediction(randomized_pd_live, fault):
    pd_case, sim, samples = randomized_pd_live
    entry, _ = samples[-1]
    frame = pd_case['frames'][-1].copy()
    if fault == 'stale':
        frame['mass_response'] = samples[-2][1]['mass_response']
    elif fault == 'wrong_preview':
        frame['mass_response'] = np.roll(entry['mass_response'], 1, axis=0)
    else:
        frame['qfrc_applied'] = np.zeros_like(entry['qfrc_applied'])
    sim.reset()
    sim.write(**pd_case['inputs'])
    for event in pd_case['frames'][:-1]:
        sim.write(**event)
        sim.step()
    sim.write(**frame)
    gate.measure(sim, pd_case['nenv'], pd_case['segments'])
    expected, rules = replay.reference(entry)
    with pytest.raises(ValueError, match='actuator_force:'):
        gate.compare(sim.read('actuator_force'), {'actuator_force': expected['actuator_force']},
                     {'actuator_force': rules['actuator_force']}, pd_case['nenv'])


@pytest.mark.parametrize('fault', ['inactive', 'twice', 'double_load'])
def test_reject_corrupt_frame(randomized_pd_live, fault):
    _, _, samples = randomized_pd_live
    entry, actual = samples[0]
    faulty = {name: actual[name] for name in replay.OUTPUTS}
    if fault == 'inactive':
        mass = actual['randomize_body_mass'].copy()
        mass[0, 1] = np.nextafter(mass[0, 1], np.float32(0))
        faulty['randomize_body_mass'] = mass
        reason = 'inactive rows changed'
    elif fault == 'twice':
        second, _ = replay.reference(entry | actual)
        faulty.update({name: value for name, value in second.items() if name.startswith('randomize_')})
        reason = 'randomize_counts: bit mismatch'
    else:
        faulty['qacc'] = actual['qacc'] + np.matvec(actual['mass_response'], entry['qfrc_applied'])
        reason = 'qacc: error/bound'
    with pytest.raises(ValueError, match=reason):
        replay.check_frame(entry, faulty)
