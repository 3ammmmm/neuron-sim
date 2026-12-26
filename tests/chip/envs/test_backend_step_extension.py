"""Trainium physics spans and uninterrupted backend control/event replay."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.state import step_batch_views as views
from neuron_sim.envs.backend_control_cycle import ObservationSelection
from neuron_sim.envs.backend_scene_observation import SceneEntity
from neuron_sim.envs.backend_scene_publication import BackendScenePublication
from neuron_sim.envs.backend_step_extension import BackendStep
from neuron_sim.envs.joint_backend import JointBackend
from tests.support.cases import joint_backend_sequence as sequence
from tests.support.cases.joint_backend_scenarios import DT, FRAME, MODEL
from tests.support.extension_case_runner import compare, digest, measure

pytestmark = pytest.mark.chip


def cases(capability, seed):
    """The runner accepts drives only; restart at the independent reset entry."""
    if capability != 'joint_backend':
        raise ValueError(capability)
    for case in sequence.cases(capability, seed):
        entries = [entry for entry, _, _ in sequence.sequence_frames(case)]
        reset = case['reset_tick']
        for suffix, span in [('before', entries[:reset]), ('after', entries[reset:])]:
            frames = [dict(ctrl=entry['ctrl']) if index % case['period'] == 0 else {}
                      for index, entry in enumerate(span, start=0 if suffix == 'before' else reset)]
            yield dict(case, name=f"{case['name']}_{suffix}", inputs=span[0], frames=frames)


def _published(backend):
    return dict(qpos=backend.joint_pos, qvel=backend.joint_vel, time=backend.time)


def _equal(actual, expected):
    for name, value in expected.items():
        assert_array_equal(actual[name], value, strict=True, err_msg=name)


def _readback(sim, sample, *fields):
    before = sim.accounting()['totals']
    live = sim.read(*fields)
    after = sim.accounting()['totals']
    sample['readback_bytes_out'] = after['bytes_out'] - before['bytes_out']
    assert sample['readback_bytes_out'] >= sum(value.nbytes for value in live.values())
    assert after['bytes_in'] == before['bytes_in']
    return live


def _resident(port, size, required):
    sample = measure(port, size, required)
    account = sample['accounting']
    assert account['host_copies'] == account['host_segments'] == 0
    assert account['totals']['bytes_in'] == account['totals']['bytes_out'] == 0
    steps = sample['plan']['steps']
    assert steps[-1]['segment'].startswith('views_batch_view_step_') and steps[-1]['launches']
    assert any(step['segment'] == 'integrate_euler' for step in steps[:-1])
    return dict(wall_seconds=sample['wall_seconds'], execute_seconds=sum(sample['execute_seconds']),
                launches=len(sample['execute_seconds']), totals=account['totals'])


def _replay(api, case, level):
    size, period = case['nenv'], case['period']
    backend = api.backend
    sim = api.sim
    sim.reset()
    previous = sequence.initial_scene(case)
    api.write(**previous)
    api.refresh()
    published = _published(backend)
    _equal(published, previous)
    start = views.snapshot(sim)
    generation, frame = start.generation.copy(), start.frame.copy()
    port = SimpleNamespace(step=sim.step, accounting=sim.accounting)
    trajectory = list(sequence.sequence_frames(case))
    samples, submissions, transfers = [], [], []
    write = sim.write

    def submit(*args, **fields):
        before = sim.accounting()['totals']
        write(*args, **fields)
        if 'ctrl' in fields:
            after = sim.accounting()['totals']
            transferred = after['bytes_in'] - before['bytes_in']
            assert transferred >= fields['ctrl'].nbytes and after['bytes_out'] == before['bytes_out']
            transfers.append(transferred)
            submissions.append(len(samples))

    def tick(n=1):
        nonlocal previous
        assert n == 1
        index = len(samples)
        inputs, target, observation = trajectory[index]
        assert submissions == list(range(0, index + 1, period))
        _equal(_published(backend), published)
        assert_array_equal(backend.ctrl, pending, strict=True)
        reset_stats = None
        if index == case['reset_tick']:
            request = case['reset']
            ids = request['env_ids']
            counts = sim.reset_counts()
            before = sim.accounting()
            receipt = api.reset(**request)
            after = sim.accounting()
            reset_stats = {name: after['totals'][name] - before['totals'][name]
                           for name in ('calls', 'bytes_in', 'bytes_out')}
            # The reset goes through Sim.reset: the reset rows are uploaded, no indexed-reset kernel runs.
            assert reset_stats['calls'] > 0 and reset_stats['bytes_in'] > 0
            assert set(after['devices']) == {'trn'}
            events = after['launches'][len(before['launches']):]
            assert not any(event['segment'].startswith('indexed_reset_') for event in events)
            rows = np.isin(np.arange(size), ids)
            assert_array_equal(sim.reset_counts(), counts + rows.astype(np.uint32))
            order = np.full(size, -1, np.intp)
            order[ids] = np.arange(len(ids))
            assert_array_equal(receipt.selected, rows, strict=True)
            assert_array_equal(receipt.request_index, order, strict=True)
            generation[ids] += 1
            frame[ids] = 0
            for name in FRAME:
                previous[name][ids] = inputs[name][ids]
            saved = views.snapshot(sim)
            assert_array_equal(saved.committed, rows)
            assert_array_equal(saved.frame, frame)
            assert_array_equal(saved.generation, generation)
            _equal({name: getattr(saved.data, name) for name in FRAME}, previous)
            _equal(_published(backend), published)
            assert_array_equal(backend.ctrl, pending, strict=True)
        entry = sim.read(*sequence.FIELDS)
        _equal(entry, dict(previous, ctrl=inputs['ctrl']))
        expected, rules = case['reference'](entry)
        sample = _resident(port, size, case['segments'])
        live = _readback(sim, sample, *sequence.FIELDS)
        _equal(live, dict(time=entry['time'] + DT, ctrl=inputs['ctrl']))
        checks = compare(live, expected, rules, size)
        chain = compare(live, target, case['reference'](inputs)[1], size)
        frame[:] += 1
        saved = views.snapshot(sim)
        assert saved.ready.all() and saved.committed.all()
        assert_array_equal(saved.frame, frame)
        assert_array_equal(saved.generation, generation)
        previous = {name: live[name] for name in FRAME}
        _equal({name: getattr(saved.data, name) for name in FRAME}, previous)
        _equal(_published(backend), published)
        assert (observation is not None) == ((index + 1) % period == 0)
        samples.append(dict(sample, tick=index, reset=reset_stats, clock=digest(live['time']),
                            action=digest(live['ctrl']), observation=observation is not None,
                            max_ratio=max(result[name]['max_ratio'] for result in (checks, chain) for name in FRAME)))

    actions = case['actions']
    backend.set_control(actions[0])
    with patch.object(sim, 'step', tick), patch.object(sim, 'write', submit):
        for cycle in range(len(actions)):
            pending = actions[(cycle + 1) % len(actions)]
            api.control(period, pending=pending)
            assert len(samples) == (cycle + 1) * period, 'wrong physical step count'
            published = _published(backend)
            _equal(published, previous)
            assert_array_equal(backend.ctrl, pending, strict=True)
    assert submissions == list(range(0, len(trajectory), period))
    return dict(name=case['name'], level=level, submissions=submissions, control_bytes_in=transfers, frames=samples)


@pytest.fixture(scope='module', params=[128, 129])
def slider(request):
    api = BackendStep(JointBackend(MODEL, request.param, 'trn'))
    api.control(1)
    return api, request.param


@pytest.mark.parametrize('level', [3, 4])
@pytest.mark.parametrize('period', [2, 4])
def test_control_trajectory(slider, period, level):
    api, size = slider
    case = next(case for case in sequence.cases('joint_backend', 0)
                if (case['nenv'], case['period']) == (size, period))
    _replay(api, case, level)


def test_missing_substep(slider):
    api, size = slider
    case = next(case for case in sequence.cases('joint_backend', 0)
                if (case['nenv'], case['period']) == (size, 4))
    advance = api.backend.step
    calls = 0

    def omit_one():
        nonlocal calls
        calls += 1
        if calls != 8:
            advance()

    with patch.object(api.backend, 'step', omit_one), pytest.raises(AssertionError, match='wrong physical step count'):
        _replay(api, case, 3)
    assert calls == 8


DUAL = f'''<mujoco><option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
  <default><geom mass="1" size=".1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><joint name="left" type="slide"/><geom/></body>
    <body><joint name="right" type="slide"/><geom/></body>
  </worldbody>
  <actuator><motor joint="left"/><motor joint="right"/></actuator>
</mujoco>'''


@pytest.fixture(scope='module')
def dual():
    api = BackendStep(JointBackend(DUAL, 129, 'trn'))
    api.control(1)
    return api


@pytest.mark.parametrize('level', [3, 4])
def test_scene_and_held_action(dual, level):
    api, size = dual, 129
    sim, backend = api.sim, api.backend
    sim.reset()
    rows = np.arange(size)
    scale = (rows.astype(np.float32) + 1) / 64
    action = np.column_stack((scale, -2 * scale))
    api.write(qpos=-action, qvel=action / 2, time=scale)
    api.refresh()
    entities = (SceneEntity('right', ('qvel', 'time', 'qpos'), (1,)),
                SceneEntity('left', ('qpos', 'qvel'), (0,)))
    initial = views.snapshot(sim)
    scene = BackendScenePublication(initial, entities)
    backend.set_control(action)
    port = SimpleNamespace(step=sim.step, accounting=sim.accounting)
    samples = []
    transfers = []
    write = sim.write

    def submit_action(*, ctrl):
        before = sim.accounting()['totals']
        write(ctrl=ctrl)
        after = sim.accounting()['totals']
        transfers.append(after['bytes_in'] - before['bytes_in'])
        assert transfers[-1] >= ctrl.nbytes and after['bytes_out'] == before['bytes_out']

    def check_scene(steps):
        velocity = action * (0.5 + steps * DT)
        position = action * (-1 + steps * DT / 2 + DT**2 * steps * (steps + 1) / 2)
        time = scale + steps * DT
        saved = views.snapshot(sim)
        selected = ObservationSelection(np.ones(size, bool), np.zeros(size, bool))
        cached = {entity.name: saved.read(env_ids=order, joint_ids=entity.joint_ids, body_ids=(), slot_ids=())
                  for entity, order in zip(entities, (rows[::-1], rows), strict=True)}
        scene.publish(saved, selected, generation=initial.generation, frame=initial.frame + steps, views=cached)
        order = np.r_[rows[::-1], 0, 128]
        result = scene.read(order)
        expected = np.column_stack((velocity[:, 1], time, position[:, 1], position[:, 0], velocity[:, 0]))
        assert_array_equal(result.values, expected[order], strict=True)
        assert_array_equal(result.frame, initial.frame[order] + steps)
        assert_array_equal(result.env_ids, order)
        assert result.valid.all() and result.committed.all()
        return dict(time=time, qpos=position, qvel=velocity)

    def tick(n=1):
        nonlocal expected_frame
        assert n == 1
        _equal(_published(backend), previous)
        index = len(samples)
        assert writes.call_count == 1
        assert_array_equal(backend.ctrl, -action, strict=True)
        sample = _resident(port, size, ('actuation', 'integrate_euler'))
        live = _readback(sim, sample, 'time', 'ctrl')
        _equal(live, dict(time=scale + (index + 1) * DT, ctrl=action))
        expected_frame = check_scene(index + 1)
        samples.append(dict(sample, tick=index, clock=digest(live['time']), action=digest(live['ctrl'])))
        _equal(_published(backend), previous)

    expected_frame = None
    with patch.object(sim, 'step', tick), patch.object(sim, 'write', wraps=submit_action) as writes:
        for count, submit in [(1, True), (3, False)]:
            previous = _published(backend)
            start = len(samples)
            api.control(count, pending=-action, submit=submit)
            assert writes.call_count == 1
            steps = start + count
            assert len(samples) == steps
            _equal(_published(backend), expected_frame)
            assert_array_equal(backend.ctrl, -action, strict=True)
