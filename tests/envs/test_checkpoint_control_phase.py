"""Replay control boundaries against the decimation checkpoint and terminal-event physical ledgers."""

from itertools import permutations

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.checkpoint_control_phase import ControlPhase, restore_control_phase
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.envs.joint_backend import JointBackend
from tests.support.cases import decimation_terminal_reference as terminal
from tests.envs import test_decimation_checkpoint_reference as reference
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations

interfaces = pytest.mark.parametrize('interface', [GymBatch, Scene, JointBackend])
migrations = pytest.mark.parametrize('source,target', list(permutations((GymBatch, Scene, JointBackend), 2)))


def _equal(actual, expected, name):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=name)


def _begin(phase, actions, sample, consumed):
    rows, indices = phase.due
    _equal(rows, np.flatnonzero(sample), 'action sampling rows')
    _equal(indices, consumed[rows] - 1, 'action identity')
    return phase.begin_step(actions[rows, indices, None] if len(rows) else None)


def _boundary(phase, tick, consumed, remaining, ctrl, completed, ended, published, owner, frame):
    assert phase.steps == tick
    state = phase.state
    _equal(state.consumed, consumed, 'consumed')
    _equal(state.remaining, remaining, 'remaining')
    _equal(state.held, np.where(remaining, consumed - 1, -1), 'held ID')
    _equal(phase.held, ctrl, 'held control')
    _equal(phase.selection.completed, completed, 'completed')
    _equal(phase.selection.terminal, ended, 'interrupted')
    _equal(phase.selection.publish, completed | ended, 'publish')
    _equal(phase.published_step, published, 'published tick')
    _equal(phase.published_action, owner, 'observation owner')
    _equal(phase.observation, frame, 'published frame')


def _replay(interface, periods, cut, path, corrupt=None, target=None):
    steps = 12
    size = len(periods)
    initial, actions = reference._scenario(periods, steps)
    expected = reference.decimation_reference(initial, actions, periods, steps)
    api = reference._make(interface, size)
    api.sim.write(**initial)
    phase = ControlPhase(api, periods)
    trajectory = []
    snapshot = phase.save(path) if cut == 0 else None

    def check(tick):
        index = tick - 1
        published = tick // periods * periods
        frame = expected['obs'][published - 1, np.arange(size)].copy()
        frame[published == 0] = 0
        _boundary(phase, tick, expected['consumed'][index], expected['remaining'][index],
                  expected['ctrl'][index], published == tick, np.zeros(size, bool), published,
                  published // periods - 1, frame)
        for name, value in api.sim.read(*reference.FIELDS).items():
            _equal(value, expected[name][index], name)

    for resumed, start in enumerate((0, cut)):
        if resumed:
            api = reference._make(target or interface, size)
            phase = restore_control_phase(api, path, snapshot, periods)
            if cut:
                check(cut)
            else:
                assert phase.steps == 0 and phase.observation is None
                assert not phase.selection.publish.any()
            if target is JointBackend:
                live = api.sim.read('time', 'ctrl', 'qpos', 'qvel')
                _equal(api.time, live['time'], 'incoming clock')
                _equal(api.ctrl, live['ctrl'], 'incoming staged control')
                _equal(api.joint_pos, live['qpos'], 'incoming position')
                _equal(api.joint_vel, live['qvel'], 'incoming velocity')
            if corrupt:
                corrupt(phase)
        for index in range(start, steps):
            held = _begin(phase, actions, expected['sample'][index], expected['consumed'][index])
            obs, done = reference._step(api, held, index + 1 - start)
            phase.finish_step(obs)
            _equal(obs, expected['obs'][index], 'observation')
            _equal(done, expected['terminated'][index], 'crossing without reset')
            check(index + 1)
            if resumed:
                _equal(obs, trajectory[index], 'continuous observation')
            else:
                trajectory.append(obs.copy())
                if index + 1 == cut:
                    snapshot = phase.save(path)


@interfaces
@pytest.mark.parametrize('periods,cut', [([4], 1), ([4] * 7, 2), ([4] * 7, 3), ([4] * 7, 4),
                                         ([3, 5, 4, 3, 4, 5, 3], 5), ([5, 3, 4] * 43, 6)])
def test_resume(interface, periods, cut, tmp_path):
    _replay(interface, np.array(periods), cut, tmp_path / 'physics')


@migrations
@pytest.mark.parametrize('cut', [0, 1, 2, 3, 4])
def test_migrate(source, target, cut, tmp_path):
    _replay(source, np.array([1, 4, 3, 5, 4, 2, 1]), cut, tmp_path / 'physics', target=target)


@migrations
def test_incompatible_periods_before_commit(source, target, tmp_path):
    api = reference._make(source, 2)
    phase = ControlPhase(api, [2, 3])
    held = phase.begin_step(np.array([[1], [2]], np.float32))
    phase.finish_step(reference._step(api, held, 1)[0])
    path = tmp_path / 'physics'
    snapshot = phase.save(path, env_ids=[17, 6])
    destination = reference._make(target, 2)
    before = destination.sim.read(*reference.FIELDS)
    with pytest.raises(ValueError, match='control cycle layout'):
        restore_control_phase(destination, path, snapshot, [2, 3], env_ids=[6, 17])
    for name, value in destination.sim.read(*reference.FIELDS).items():
        _equal(value, before[name], name)
    restored = restore_control_phase(destination, path, snapshot, [3, 2], env_ids=[6, 17])
    _equal(restored.state.remaining, np.array([2, 1]), 'reordered countdown')
    _equal(restored.begin_step(), held[::-1], 'reordered held control')


def _reset(api, frame, rows):
    reset = api.reset if isinstance(api, GymBatch) else api.sim.reset
    reset(rows, qpos=frame.qpos[rows], qvel=frame.qvel[rows])
    if isinstance(api, JointBackend):
        api.refresh()
    for name, value in api.sim.read('qpos', 'qvel', 'time', 'ctrl').items():
        _equal(value, getattr(frame, name), 'reset ' + name)


def _terminal_step(api, held):
    if isinstance(api, GymBatch):
        obs, _, done, truncated, _ = api.step(held)
        assert not truncated.any()
        return obs, done
    if isinstance(api, Scene):
        api.set_controls({'cart': held})
        api.step()
        joint = api.get_entity('cart').get_joint_state()
        obs = np.concatenate((joint['qpos'], joint['qvel']), axis=1)
    else:
        old = api.time
        api.set_control(held)
        api.write_data_to_sim()
        api.step()
        _equal(api.time, old, 'unrefreshed clock')
        api.refresh()
        obs = np.concatenate((api.joint_pos, api.joint_vel), axis=1)
    return obs, obs[:, 0] > 0


@interfaces
@pytest.mark.parametrize('period,cut', [(1, 1), (5, 1), (5, 3), (5, 5)])
def test_async_terminal(interface, period, cut, tmp_path):
    _terminal_replay(interface, interface, period, cut, tmp_path)


@migrations
def test_migrate_async_terminal(source, target, tmp_path):
    _terminal_replay(source, target, 5, 3, tmp_path)


def _terminal_replay(source, target, period, cut, tmp_path):
    logical = np.array([3, 1, 4, 6, 5, 2, 0])
    initial, actions, events = terminal.scenario(logical, period)
    path = tmp_path / 'physics'

    def make(interface):
        if interface is GymBatch:
            return GymBatch(terminal.MODEL, len(logical), terminated=lambda state: state['qpos'][:, 0] > 0)
        return interface(terminal.MODEL, len(logical))

    api = make(source)
    _reset(api, initial, np.arange(len(logical)))
    phase = ControlPhase(api, period)
    published = np.zeros_like(logical)
    owner = np.full_like(logical, -1)
    frame = np.zeros((len(logical), 2), np.float32)
    ledger = []
    snapshot = None
    for tick, event in enumerate(events, 1):
        advanced = event.advanced
        obs = np.concatenate((advanced.qpos, advanced.qvel), axis=1)
        completed = advanced.elapsed % period == 0
        publish = completed | event.terminal
        published[publish] = tick
        owner[publish] = event.count[publish] - 1
        frame[publish] = obs[publish]
        remaining = np.where(publish, 0, period - advanced.elapsed % period)
        boundary = (tick, event.count, remaining, advanced.ctrl, completed, event.terminal,
                    published.copy(), owner.copy(), frame.copy())
        ledger.append((event, obs, boundary))

    for start in (0, cut):
        if start:
            api = make(target)
            phase = restore_control_phase(api, path, snapshot, period, env_ids=logical)
            _boundary(phase, *ledger[cut - 1][2])
            if target is JointBackend:
                _equal(api.time, ledger[cut - 1][0].reset.time, 'restored reset clock')
        for tick, (event, expected, boundary) in enumerate(ledger[start:], start + 1):
            held = _begin(phase, actions, event.sample, event.count)
            obs, ended = _terminal_step(api, held)
            _equal(ended, event.terminal, 'asynchronous terminal')
            _equal(obs, expected, 'pre-reset observation')
            _equal(api.sim.read('time')['time'], event.advanced.time, 'physical clock')
            phase.finish_step(obs, ended)
            if ended.any():
                _reset(api, event.reset, np.flatnonzero(ended)[::-1])
            _boundary(phase, *boundary)
            if tick == cut:
                snapshot = phase.save(path, env_ids=logical)


def _repeat(phase):
    state = phase.state
    state.consumed[state.remaining == 0] -= 1
    phase._cycle.restore_state(state)


def _skip_last(phase):
    state = phase.state
    last = state.remaining == 1
    state.remaining[last] = 0
    state.held[last] = -1
    phase._cycle.restore_state(state)


@pytest.mark.parametrize('corrupt,label', [(_repeat, 'action identity'), (_skip_last, 'action sampling rows')])
def test_bad_resume(corrupt, label, tmp_path):
    with pytest.raises(AssertionError, match=label):
        _replay(GymBatch, np.array([3, 4, 5]), 3, tmp_path / 'physics', corrupt)


@pytest.mark.parametrize('corrupt', [_repeat, _skip_last])
def test_reject_inconsistent_boundary(corrupt, tmp_path):
    api = reference._make(GymBatch, 2)
    phase = ControlPhase(api, [1, 2])
    held = phase.begin_step(np.ones((2, 1), np.float32))
    phase.finish_step(reference._step(api, held, 1)[0])
    corrupt(phase)
    path = tmp_path / 'physics'
    snapshot = phase.save(path)
    target = reference._make(JointBackend, 2)
    with pytest.raises(ValueError, match='control phase boundary'):
        restore_control_phase(target, path, snapshot, [1, 2])
    _equal(target.sim.read('time')['time'], np.zeros(2, np.float32), 'no partial commit')


@pytest.mark.parametrize('reverse', [False, True])
def test_migration_rejects_episode_limit(reverse, tmp_path):
    source = GymBatch(reference.MODEL, max_episode_steps=3)
    target = reference._make(Scene, 1)
    if reverse:
        source, target = target, source
    path = tmp_path / 'physics'
    snapshot = ControlPhase(source, 2).save(path)
    with pytest.raises(ValueError, match='episode limit'):
        restore_control_phase(target, path, snapshot, 2)


def test_pending_and_mismatch(tmp_path):
    api = reference._make(Scene, 2)
    phase = ControlPhase(api, [2, 3])
    path = tmp_path / 'physics'
    snapshot = phase.save(path)
    phase.begin_step(np.ones((2, 1), np.float32))
    with pytest.raises(RuntimeError, match='pending'):
        phase.save(path)
    with pytest.raises(ValueError, match='layout'):
        restore_control_phase(api, path, snapshot, [3, 2])
    with pytest.raises(ValueError, match='mismatched'):
        restore_control_phase(api, path, snapshot[:-1], [2, 3])


def test_stale_frame_and_staged_control(tmp_path):
    api = reference._make(JointBackend, 2)
    phase = ControlPhase(api, [3, 2])
    control = np.array([[1], [2]], np.float32)
    api.set_control(phase.begin_step(control))
    api.write_data_to_sim()
    api.step()
    phase.finish_step(api.sim.read('qpos')['qpos'])
    api.set_control(-control)
    path = tmp_path / 'physics'
    snapshot = phase.save(path, env_ids=[11, 8])
    target = reference._make(JointBackend, 2)
    restored = restore_control_phase(target, path, snapshot, [2, 3], env_ids=[8, 11])
    _equal(target.ctrl, -control[::-1], 'staged')
    _equal(target.time, np.zeros(2, np.float32), 'still unpublished')
    _equal(target.sim.read('ctrl')['ctrl'], control[::-1], 'submitted')
    _equal(restored.begin_step(), control[::-1], 'held without sampling')
    target.refresh()
    _equal(target.time, np.full(2, reference.DT, np.float32), 'live')


def test_declared_advance_and_episode_clock(tmp_path):
    api = reference._make(GymBatch, 1)
    enable(api.sim, ADVANCE)
    api.sim.write(qvel=np.ones((1, 1), np.float32))
    phase = ControlPhase(api, 2)
    obs, *_ = api.step(phase.begin_step(np.zeros((1, 1), np.float32)))
    phase.finish_step(obs)
    path = tmp_path / 'physics'
    snapshot = phase.save(path)
    target = reference._make(GymBatch, 1)
    enable(target.sim, ADVANCE)
    restored = restore_control_phase(target, path, snapshot, 2)
    _equal(read_state(target.sim)['memory'], np.array([[3]], np.float32), 'no advance on restore')
    obs, _, _, _, info = target.step(restored.begin_step())
    restored.finish_step(obs)
    assert restored.steps == 2
    _equal(info['elapsed_steps'], np.array([1]), 'independent episode clock')
    _equal(read_state(target.sim)['memory'], np.array([[4]], np.float32), 'one final advance')
