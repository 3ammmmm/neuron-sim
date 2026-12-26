"""Compare the host ledger with explicit action slots and real batch APIs."""

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.control_episode_boundary import ControlEpisodeBoundary
from neuron_sim.envs.joint_backend import JointBackend
from tests.support.cases.decimation_terminal_reference import MODEL, restart, scenario


def _events(period, terminated, truncated):
    slots = []
    episode = elapsed = consumed = 0
    for stop, limit in zip(terminated, truncated, strict=True):
        sample = not slots
        if sample:
            slots = list(range(period, 0, -1))
            consumed += 1
        substep = slots.pop()
        elapsed += 1
        cancelled = 0
        if stop or limit:
            cancelled = len(slots)
            slots.clear()
        yield episode, consumed - 1, sample, substep, elapsed, consumed, len(slots), cancelled
        if stop or limit:
            episode += 1
            elapsed = 0


def _equal(actual, expected, name):
    np.testing.assert_array_equal(actual, np.asarray(expected), strict=True, err_msg=name)


@pytest.mark.parametrize('periods', [[1], [5], [2, 5, 3, 1, 4, 5, 7], [5, 1, 3] * 43])
@pytest.mark.parametrize('end', ['first', 'middle', 'last', 'never', 'mixed'])
def test_event_ledger(periods, end):
    ticks = np.arange(1, 24)
    terminated = np.zeros((len(periods), len(ticks)), bool)
    truncated = np.zeros_like(terminated)
    for row, period in enumerate(periods):
        if end == 'mixed':
            terminated[row] = (ticks + row) % (period + 1) == 0
            truncated[row] = (ticks + row) % 5 == 0
        elif end != 'never':
            length = {'first': 1, 'middle': (period + 1) // 2, 'last': period}[end]
            terminated[row] = ticks % length == 0
    rows = [_events(period, terminated[row], truncated[row]) for row, period in enumerate(periods)]
    ledger = ControlEpisodeBoundary(periods)
    for index, events in enumerate(zip(*rows, strict=True)):
        step = ledger.begin()
        result = ledger.finish(terminated[:, index], truncated[:, index])
        assert result.physics_steps == index + 1
        _equal(result.reset_ids, np.flatnonzero(terminated[:, index] | truncated[:, index]), 'reset_ids')
        names = ('episode', 'action_index', 'sample', 'substep', 'elapsed_steps', 'consumed', 'remaining', 'cancelled')
        for name, expected in zip(names, zip(*events, strict=True), strict=True):
            _equal(getattr(step if hasattr(step, name) else result, name), expected, name)


@pytest.mark.parametrize('interface', [GymBatch, Scene, JointBackend])
@pytest.mark.parametrize('period', [1, 3, 4, 5])
def test_batch_contract(interface, period):
    logical = np.array([3, 1, 6, 4, 2, 5, 0])
    initial, actions, events = scenario(logical, period)
    if interface is GymBatch:
        api = interface(MODEL, len(logical), terminated=lambda state: state['qpos'][:, 0] > 0)
        reset = api.reset
    else:
        api = interface(MODEL, len(logical))
        reset = api.sim.reset
    reset(qpos=initial.qpos, qvel=initial.qvel)
    ledger = ControlEpisodeBoundary(np.full_like(logical, period))
    held = initial.ctrl.copy()
    for event in events:
        step = ledger.begin()
        _equal(step.sample, event.sample, 'sample')
        rows = np.flatnonzero(step.sample)
        held[rows, 0] = actions[rows, step.action_index[rows]]
        _equal(held, event.advanced.ctrl, 'held')
        if interface is GymBatch:
            obs, _, terminated, truncated, info = api.step(held)
            result = ledger.finish(terminated, truncated)
            _equal(result.elapsed_steps, info['elapsed_steps'], 'GymBatch elapsed')
            position = obs[:, :1]
        elif interface is Scene:
            if rows.size:
                api.set_controls({'cart': held})
            api.step()
            position = api.get_entity('cart').get_joint_state()['qpos']
            result = ledger.finish(position[:, 0] > 0)
        else:
            if rows.size:
                api.set_control(held)
                api.write_data_to_sim()
            api.step()
            api.refresh()
            position = api.joint_pos
            result = ledger.finish(position[:, 0] > 0)
        _equal(position, event.advanced.qpos, 'pre-reset observation')
        _equal(result.elapsed_steps, event.advanced.elapsed, 'elapsed')
        _equal(result.consumed, event.count, 'consumed')
        _equal(result.reset_ids, np.flatnonzero(event.terminal), 'reset_ids')
        if result.reset_ids.size:
            ids = result.reset_ids[::-1]
            qpos = restart(logical[ids])
            reset(ids, qpos=qpos, qvel=np.zeros_like(qpos))


@pytest.mark.parametrize('periods', [[], [0], [-1], [True], [1.5], [[3]], [2**63]])
def test_invalid_periods(periods):
    with pytest.raises(ValueError, match='periods'):
        ControlEpisodeBoundary(periods)


def test_single_consumption_and_retry():
    ledger = ControlEpisodeBoundary([3, 2])
    ledger.begin()
    with pytest.raises(RuntimeError):
        ledger.begin()
    with pytest.raises(ValueError, match='terminated'):
        ledger.finish([0, 1])
    with pytest.raises(ValueError, match='truncated'):
        ledger.finish([True, False], [False])
    result = ledger.finish([True, False], [True, False])
    with pytest.raises(RuntimeError):
        ledger.finish([True, False])
    assert result.physics_steps == 1
    _equal(result.cancelled, [2, 0], 'cancelled')
    _equal(ledger.begin().action_index, [1, 0], 'next action')
    _equal(result.consumed, [1, 1], 'saved count')


def test_detached_snapshots():
    periods = np.array([4, 3])
    ledger = ControlEpisodeBoundary(periods)
    periods[:] = 1
    step = ledger.begin()
    step.episode[:] = 99
    result = ledger.finish([False, True])
    result.elapsed_steps[:] = 0
    result.consumed[:] = 0
    following = ledger.begin()
    _equal(following.episode, [0, 1], 'episode')
    _equal(following.substep, [2, 1], 'substep')
    _equal(following.action_index, [0, 1], 'action_index')
