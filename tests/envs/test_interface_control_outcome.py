"""Compare physical return tapes to independent, per-environment ledgers."""

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.interface_control_outcome import control_outcome
from neuron_sim.envs.joint_backend import JointBackend
from tests.support.cases.control_events import LIMIT, _expected, origin
from tests.support.cases.decimation_terminal_reference import DT, MODEL
from tests.support.cases.control_period_reference import control_period_reference as reference


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _advance(api, action):
    if isinstance(api, GymBatch):
        return api.step(action)[:4]
    if isinstance(api, Scene):
        api.set_controls({'cart': action})
        api.step()
        state = api.get_entity('cart').get_joint_state()
        obs = np.column_stack((state['qpos'], state['qvel']))
        clock = api.sim.read('time')['time']
    else:
        api.set_control(action)
        api.write_data_to_sim()
        api.step()
        api.refresh()
        obs = np.column_stack((api.joint_pos, api.joint_vel))
        clock = api.time
    return obs, obs[:, 0] + 2 * obs[:, 1], obs[:, 0] > 0, clock >= LIMIT * DT


@pytest.mark.parametrize('interface', [GymBatch, Scene, JointBackend])
@pytest.mark.parametrize('period,size', [(1, 1), (3, 7), (4, 9), (5, 7)])
def test_physical_cycles(interface, period, size):
    order = np.random.default_rng(1255).permutation(size)
    ticks = 2 * period
    actions = ((order[:, None] + 8 * np.arange(ticks + 1)) / 256).astype(np.float32)
    streams = [[event for event in _expected(env, period, commands, ticks) if event.kind == 'advance']
               for env, commands in zip(order, actions, strict=True)]
    options = {}
    if interface is GymBatch:
        options = dict(max_episode_steps=LIMIT, terminated=lambda state: state['qpos'][:, 0] > 0,
                       reward=lambda state: state['qpos'][:, 0] + 2 * state['qvel'][:, 0])
    api = interface(MODEL, size, device='reference', **options)
    reset = api.reset if interface is GymBatch else api.sim.reset
    frames = []
    for events in zip(*streams, strict=True):
        ids = [row for row, event in enumerate(events) if event.time == DT]
        if ids:
            start = np.array([[origin(order[row], events[row].episode)] for row in ids], np.float32)
            reset(ids, qpos=start, qvel=np.ones_like(start))
        action = np.array([[event.ctrl] for event in events], np.float32)
        frames.append(_advance(api, action))

    rows = np.arange(size)[:, None]
    history = [np.stack(field, axis=1) for field in zip(*frames, strict=True)]
    for cycle in (0, 1):
        windows = [[event for event in stream if event.cycle == cycle] for stream in streams]
        starts = np.array([window[0].tick for window in windows])
        tick = starts[:, None] + np.arange(period)
        obs, reward, terminated, truncated = [field[rows, tick - 1] for field in history]
        if interface is not GymBatch:
            obs = {'qpos': obs[..., :1], 'qvel': obs[..., 1:]}
        result = control_outcome(tick, reward, np.ones_like(terminated), terminated, truncated, obs)
        final = result.final_observation
        if interface is not GymBatch:
            final = np.column_stack((final['qpos'], final['qvel']))
        for row, window in enumerate(windows):
            end = window[-1]
            _equal(result.accepted[row], np.arange(period) < len(window))
            assert result.steps[row] == len(window)
            assert result.completion_step[row] == end.tick
            assert result.terminated[row] == end.terminated
            assert result.truncated[row] == end.truncated
            total = sum(event.obs[0] + 2 * event.obs[1] for event in window)
            _equal(result.reward[row], np.float32(total))
            _equal(final[row], np.array(end.obs, np.float32))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('width', [0, 1, 5])
def test_padded_prefix(dtype, width):
    shape = (129, width)
    row, slot = np.indices(shape)
    valid = slot != row % 6
    terminated = (row % 2 == 0) & (slot == 2)
    truncated = (row % 3 == 0) & (slot == 2)
    reward = np.stack((row - slot, row + slot), axis=-1).astype(dtype)
    obs = (row * 10 + slot).astype(dtype)
    tick = (row * 100 + slot).astype(np.int64)
    expected = reference(reward, np.ones(shape, dtype), valid, terminated, truncated, obs)
    total, _, count, final, terminal, timeout, _ = expected
    accepted = slot < count[:, None]
    reward[~accepted] = np.nan
    obs[~accepted] = np.inf
    tick[~accepted] = -1
    terminated[~accepted] = truncated[~accepted] = True
    result = control_outcome(tick, reward, valid, terminated, truncated, obs)
    _equal(result.accepted, accepted)
    _equal(result.steps, count)
    _equal(result.completion_step, np.where(count, np.arange(129) * 100 + count - 1, -1))
    _equal(result.reward, total)
    _equal(result.final_observation, final)
    _equal(result.terminated, terminal)
    _equal(result.truncated, timeout)


def test_replay_and_detached_snapshots():
    tick = np.array([[8, 9], [2, 3]])
    valid = np.ones_like(tick, bool)
    flags = ~valid
    reward = tick.astype(np.float32)
    obs = {'clock': tick, 'state': reward[:, :, None]}
    for _ in range(2):
        result = control_outcome(tick, reward, valid, flags, flags, obs)
        _equal(result.reward, np.array([17, 5], np.float32))
    tick.fill(0)
    reward.fill(0)
    valid.fill(False)
    flags.fill(True)
    _equal(result.final_observation['clock'], np.array([9, 3]))
    _equal(result.final_observation['state'], np.array([[9], [3]], np.float32))
    assert result.accepted.all() and not result.terminated.any() and not result.truncated.any()


@pytest.mark.parametrize('last', [1, 2])
def test_reject_duplicate_or_stale_physical_step(last):
    tick = np.array([[2, last]])
    valid = np.ones_like(tick, bool)
    with pytest.raises(ValueError, match='increase'):
        control_outcome(tick, tick.astype(np.float32), valid, ~valid, ~valid, tick)
