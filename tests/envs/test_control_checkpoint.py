"""Resume real batch wrappers against independent Euler and action ledgers."""

import numpy as np
import pytest

from neuron_sim import randomize
from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.control_checkpoint import ControlState, restore_control_checkpoint, save_control_checkpoint
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS, save_state
from tests.support.cases.decimation_terminal_reference import MODEL, restart, scenario
from tests.envs.test_decimation_checkpoint_reference import MODEL as FILTER, _scenario, decimation_reference


INTERFACES = (GymBatch, Scene, JointBackend)


def _make(interface, size, model=MODEL, limit=None):
    if interface is GymBatch:
        return interface(model, size, terminated=lambda state: state['qpos'][:, 0] > 0,
                         max_episode_steps=limit)
    return interface(model, size)


def _empty(size):
    return ControlState(np.zeros(size, np.int64), np.zeros(size, np.int64),
                        np.zeros((size, 1), np.float32), np.zeros(size, bool),
                        np.zeros(size, bool), np.zeros((size, 2), np.float32), np.zeros(size, bool))


def _equal(actual, expected, name):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=name)


def _advance(api, state, actions, periods, elapsed, sample, count):
    due = state.remaining == 0
    _equal(due, sample, 'sample rows')
    state.held[due, 0] = actions[due, state.consumed[due]]
    state.consumed[due] += 1
    _equal(state.consumed, count, 'next action index')
    state.remaining[due] = periods[due]
    state.remaining -= 1
    state.reset.fill(False)
    if isinstance(api, GymBatch):
        obs, _, state.terminated, state.truncated, info = api.step(state.held)
        _equal(info['elapsed_steps'], elapsed, 'episode steps')
    else:
        if isinstance(api, Scene):
            api.set_controls({'cart': state.held})
            api.step()
            joint = api.get_entity('cart').get_joint_state()
            obs = np.concatenate((joint['qpos'], joint['qvel']), axis=1)
        else:
            api.set_control(state.held)
            api.write_data_to_sim()
            api.step()
            api.refresh()
            obs = np.concatenate((api.joint_pos, api.joint_vel), axis=1)
        state.terminated = obs[:, 0] > 0
    done = state.terminated | state.truncated
    state.final_observation = np.where(done[:, None], obs, 0)
    return obs


def _check_frame(api, frame, order):
    for name, value in api.sim.read('time', 'qpos', 'qvel', 'ctrl').items():
        _equal(value, getattr(frame, name)[order], name)


def _reset(api, state, order):
    slots = np.flatnonzero((state.terminated | state.truncated) & ~state.reset)[::-1]
    if slots.size:
        target = api if isinstance(api, GymBatch) else api.sim
        target.reset(slots, qpos=restart(order[slots]))
        state.remaining[slots] = 0
        state.reset[slots] = True


@pytest.mark.parametrize('interface', INTERFACES)
@pytest.mark.parametrize('size,cut,after_reset', [
    (4, 0, False), (4, 1, False), (4, 2, True), (4, 3, False), (4, 4, False),
    (129, 1, True), (129, 2, False), (129, 4, True), (129, 5, False),
])
def test_episode_replay(interface, size, cut, after_reset, tmp_path):
    logical = np.arange(size)
    ids = logical * 13 + 17
    initial, actions, events = scenario(logical, 4)
    source = _make(interface, size)
    source.sim.write(qpos=initial.qpos, qvel=initial.qvel)
    cursor = _empty(size)
    path = tmp_path / 'physics'
    runs = [(source, cursor, logical)]

    def checkpoint():
        snapshot = save_control_checkpoint(source, path, cursor, env_ids=ids, periods=4)
        order = np.random.default_rng(1213).permutation(size)
        target = _make(interface, size)
        restored = restore_control_checkpoint(target, path, snapshot, env_ids=ids[order], periods=4)
        for name, values in vars(cursor).items():
            _equal(getattr(restored, name), values[order], name)
        runs.append((target, restored, order))

    if cut == 0:
        checkpoint()
    for tick, event in enumerate(events, 1):
        frame = event.advanced
        expected = np.concatenate((frame.qpos, frame.qvel), axis=1)
        for api, state, order in runs:
            obs = _advance(api, state, actions[order], np.full(size, 4), frame.elapsed[order],
                           event.sample[order], event.count[order])
            _equal(obs, expected[order], 'transition observation')
            _equal(state.terminated, event.terminal[order], 'termination')
            _equal(state.remaining, -frame.elapsed[order] % 4, 'remaining')
            _check_frame(api, frame, order)
        if tick == cut and not after_reset:
            checkpoint()
        for api, state, order in runs:
            _reset(api, state, order)
        if tick == cut and after_reset:
            checkpoint()
        for api, state, order in runs:
            _check_frame(api, event.reset or frame, order)
            _equal(state.reset, event.terminal[order], 'reset committed')
            final = np.where(event.terminal[:, None], expected, 0)
            _equal(state.final_observation, final[order], 'terminal observation owner')


@pytest.mark.parametrize('interface', INTERFACES)
def test_mixed_periods_nonzero_clock(interface, tmp_path):
    ids = np.arange(129)
    periods = 3 + ids % 3
    initial, actions = _scenario(periods, 9)
    reference = decimation_reference(initial, actions, periods, 9)
    api = _make(interface, len(ids), FILTER)
    api.sim.write(**initial)
    state = _empty(len(ids))
    order = ids
    for tick in range(9):
        if tick == 3:
            path = tmp_path / 'physics'
            record = save_control_checkpoint(api, path, state, env_ids=ids, periods=periods)
            order = ids[::-1]
            api = _make(interface, len(ids), FILTER)
            state = restore_control_checkpoint(api, path, record, env_ids=order, periods=periods[order])
        expected = {name: values[tick, order] for name, values in reference.items()}
        obs = _advance(api, state, actions[order], periods[order], np.full(len(ids), tick + 1),
                       expected['sample'], expected['consumed'])
        _equal(obs, expected['obs'], 'observation')
        _equal(state.remaining, expected['remaining'], 'hold countdown')
        _equal(state.terminated, expected['terminated'], 'termination')
        for name, values in api.sim.read('time', 'act', 'ctrl', 'qacc_warmstart').items():
            _equal(values, expected[name], name)


@pytest.mark.parametrize('interface', INTERFACES)
def test_sampled_before_first_application(interface, tmp_path):
    path = tmp_path / 'physics'
    ids = np.arange(4)
    source = _make(interface, 4)
    state = _empty(4)
    state.held[:, 0] = ids + 1
    state.remaining[:] = 3
    state.consumed[:] = 1
    record = save_control_checkpoint(source, path, state, env_ids=ids, periods=3)
    target = _make(interface, 4)
    resumed = restore_control_checkpoint(target, path, record, env_ids=ids, periods=3)
    for tick in range(1, 5):
        obs = _advance(target, resumed, np.full((4, 2), 10, np.float32), np.full(4, 3),
                       np.full(4, tick), np.full(4, tick == 4), np.full(4, 1 + (tick == 4)))
        velocity = (min(tick, 3) * (ids + 1) + 10 * (tick == 4)) / 16
        _equal(obs[:, 1], velocity.astype(np.float32), 'first application')


def test_backend_unpublished_and_pending(tmp_path):
    path = tmp_path / 'physics'
    api = JointBackend(MODEL, 4)
    rows = np.arange(4)
    position = rows[:, None].astype(np.float32)
    api.sim.write(qpos=position)
    api.refresh()
    api.set_control(position + 1)
    api.write_data_to_sim()
    api.step()
    api.set_control(position + 2)
    state = _empty(4)
    state.consumed[:] = 1
    state.held[:] = position + 1
    state.remaining[:] = 2
    record = save_control_checkpoint(api, path, state, env_ids=rows, periods=3)
    target = JointBackend(MODEL, 4)
    restore_control_checkpoint(target, path, record, env_ids=rows[::-1], periods=3)
    _equal(target.joint_pos, position[::-1], 'stale frame')
    _equal(target.time, np.zeros(4, np.float32), 'published time')
    _equal(target.ctrl, position[::-1] + 2, 'pending')
    target.step()
    target.refresh()
    _equal(target.joint_vel, (position[::-1] + 1) / 8, 'submitted')
    target.write_data_to_sim()
    target.step()
    target.refresh()
    _equal(target.joint_vel, (3 * position[::-1] + 4) / 16, 'new submission')


def test_gym_partial_reset_truncation(tmp_path):
    api = _make(GymBatch, 4, limit=2)
    ids = np.arange(4)
    state = _empty(4)
    api.step(state.held)
    api.reset([0, 2])
    api.sim.write(qpos=ids[:, None].astype(np.float32))
    obs, _, state.terminated, state.truncated, _ = api.step(state.held)
    state.final_observation = obs.copy()
    state.consumed[:] = [3, 4, 5, 6]
    state.remaining[:] = 1
    path = tmp_path / 'physics'
    record = save_control_checkpoint(api, path, state, env_ids=ids, periods=2)
    api.reset()
    state.final_observation.fill(-1)
    order = [3, 0, 1, 2]
    restored = restore_control_checkpoint(api, path, record, env_ids=order, periods=2)
    _equal(restored.truncated, np.array([True, False, True, False]), 'truncation')
    _equal(restored.terminated, np.array([True, False, True, True]), 'termination')
    _equal(restored.final_observation, obs[order], 'final observation')
    _equal(restored.consumed, np.array([6, 3, 4, 5]), 'explicit action index')
    api.reset([2])
    _, _, _, truncated, info = api.step(restored.held)
    _equal(info['elapsed_steps'], np.array([3, 2, 1, 2]), 'elapsed')
    _equal(truncated, np.array([True, True, False, True]), 'continued truncation')


@pytest.mark.parametrize('fault', ['interface', 'limit', 'ids', 'duplicate', 'periods', 'bytes',
                                  'truncated', 'physics', 'other', 'model', 'width'])
def test_reject_without_commit(fault, tmp_path):
    path = tmp_path / 'physics'
    ids = np.arange(4)
    periods = ids + 1
    source = GymBatch(MODEL, 4)
    snapshot = save_control_checkpoint(source, path, _empty(4), env_ids=ids, periods=periods)
    model = MODEL
    if fault == 'width':
        model = MODEL.replace('</actuator>', '<motor joint="slide"/></actuator>')
    if fault == 'model':
        model = MODEL.replace('mass="1"', 'mass="2"')
    target = _make(Scene if fault == 'interface' else GymBatch, 4, model, 2 if fault == 'limit' else None)
    target.sim.write(time=np.ones(4, np.float32))
    before = target.sim.read(*STATE_FIELDS)
    if fault == 'ids':
        ids[0] = 99
    if fault == 'duplicate':
        ids[0] = 1
    if fault == 'periods':
        periods = periods[::-1]
    if fault == 'bytes':
        snapshot = snapshot[:-1] + bytes([snapshot[-1] ^ 1])
    if fault == 'truncated':
        snapshot = snapshot[:40]
    if fault == 'physics':
        path.write_bytes(path.read_bytes()[:-1])
    if fault == 'other':
        source.sim.write(qvel=np.ones((4, 1), np.float32))
        save_state(source.sim, path)
    with pytest.raises(ValueError):
        restore_control_checkpoint(target, path, snapshot, env_ids=ids, periods=periods)
    for name, values in target.sim.read(*STATE_FIELDS).items():
        _equal(values, before[name], name)


def test_scene_same_width_wrong_entity(tmp_path):
    path = tmp_path / 'physics'
    ids = np.arange(4)
    record = save_control_checkpoint(Scene(MODEL, 4), path, _empty(4), env_ids=ids, periods=1)
    target = Scene(MODEL.replace('name="cart"', 'name="other"'), 4)
    with pytest.raises(ValueError, match='action layout'):
        restore_control_checkpoint(target, path, record, env_ids=ids, periods=1)


@pytest.mark.parametrize('field,value', [
    ('consumed', np.array([0, 0, -1, 0])), ('remaining', np.array([1, 0, 0, 0])),
    ('remaining', np.array([0, 4, 0, 0])), ('held', np.zeros((4, 2), np.float32)),
    ('terminated', np.zeros(4, np.int64)), ('final_observation', np.zeros((3, 2))),
])
def test_invalid_state_does_not_overwrite(tmp_path, field, value):
    path = tmp_path / 'physics'
    path.write_bytes(b'previous')
    state = _empty(4)
    state.consumed[1] = 1
    setattr(state, field, value)
    with pytest.raises(ValueError):
        save_control_checkpoint(GymBatch(MODEL, 4), path, state, env_ids=np.arange(4), periods=3)
    assert path.read_bytes() == b'previous'


def test_attached_topic_is_refused(tmp_path):
    """A wrapper whose Sim keeps topic state cannot use the integration-only archive; nothing is written or changed."""
    topic = [randomize.Options(mass=(0.5, 1.5), seed=5)]
    path = tmp_path / 'physics'
    path.write_bytes(b'previous')
    with pytest.raises(ValueError, match='sim.save / sim.restore'):
        save_control_checkpoint(GymBatch(MODEL, 4, options=topic), path, _empty(4), env_ids=np.arange(4), periods=3)
    assert path.read_bytes() == b'previous'
    record = save_control_checkpoint(GymBatch(MODEL, 4), path, _empty(4), env_ids=np.arange(4), periods=3)
    target = GymBatch(MODEL, 4, options=topic)
    before = target.sim.read(*STATE_FIELDS)
    with pytest.raises(ValueError, match='sim.save / sim.restore'):
        restore_control_checkpoint(target, path, record, env_ids=np.arange(4), periods=3)
    after = target.sim.read(*STATE_FIELDS)
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)
