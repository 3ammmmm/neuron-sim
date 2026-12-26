"""Step identity, delayed delivery and explicit reset over compact Gym rows."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_transition_binding import GymTransitionBinding
from tests.support.cases.gym_batch_scenarios import Reset, episode_events, reference_frames, slide_model


def _check(actual, expected):
    for field, target in zip(actual[:4], expected[:4], strict=True):
        np.testing.assert_array_equal(field, target, strict=True)
    assert len(actual) == 5 and set(actual[4]) == {'elapsed_steps'}
    np.testing.assert_array_equal(actual[4]['elapsed_steps'], expected[4]['elapsed_steps'], strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_delayed_gym_replay(nenv):
    model = slide_model()
    batch = GymBatch(model, nenv, device='reference', max_episode_steps=3,
                     reward=lambda state: state['qvel'][:, 1] - state['ctrl'][:, 1],
                     terminated=lambda state: state['qvel'][:, 0] > 0.0625)
    binding = GymTransitionBinding(nenv, batch.action_width)
    rng = np.random.default_rng(1224)
    history = []
    for event, state, elapsed in reference_frames(model, nenv, episode_events(nenv, 1197)):
        if isinstance(event, Reset):
            batch.reset(event.ids, **event.overrides)
            binding.reset(event.ids)
            continue
        order = rng.permutation(nenv)
        tickets = binding.submit(event[order], env_ids=order)
        by_id = dict(zip(order, tickets, strict=True))
        step = batch.step(event)
        finish = rng.permutation(nenv)
        ctrl = batch.sim.read('ctrl', env_ids=finish)['ctrl']
        binding.complete([by_id[env] for env in finish], ctrl, completed=np.ones(nenv, bool))
        binding.publish([by_id[env] for env in range(nenv)], step)
        ids = rng.permutation(nenv)
        expected = (np.column_stack((state['qpos'], state['qvel']))[ids],
                    state['qvel'][ids, 1] - event[ids, 1], state['qvel'][ids, 0] > 0.0625,
                    elapsed[ids] >= 3, {'elapsed_steps': elapsed[ids]})
        history.append(([by_id[env] for env in ids], expected))
        for field in (*step[:4], step[4]['elapsed_steps']):
            field.fill(0)
    for tickets, expected in reversed(history):
        _check(binding.take(tickets), expected)


def _step(*counts, value=7):
    rows = np.arange(len(counts), dtype=np.float32)
    return (rows[:, None] + value, rows - value, rows == 0, rows == 1,
            {'elapsed_steps': np.array(counts, np.int64)})


def _finish(binding, tickets, ctrl):
    binding.complete(tickets, ctrl, completed=np.ones(len(tickets), bool))


def test_identical_action_different_steps():
    binding = GymTransitionBinding(1, 1)
    action = np.ones((1, 1), np.float32)
    first = binding.submit(action)
    _finish(binding, first, action)
    second = binding.submit(action)
    with pytest.raises(ValueError):
        _finish(binding, first, action)
    with pytest.raises(ValueError):
        binding.publish(second, _step(2))
    _finish(binding, second, action)
    with pytest.raises(ValueError):
        binding.publish(second, _step(1))
    binding.publish(second, _step(2, value=9))
    binding.publish(first, _step(1))
    _check(binding.take(first), _step(1))
    _check(binding.take(second), _step(2, value=9))


def test_partial_completion_does_not_release_pending_row():
    binding = GymTransitionBinding(7, 1)
    action = np.array([[2], [3]], np.float32)
    done, pending = binding.submit(action, env_ids=[6, 2])
    binding.complete([pending, done], action[::-1], completed=np.array([False, True]))
    with pytest.raises(ValueError):
        binding.publish([done, pending], _step(1, 1))
    with pytest.raises(ValueError):
        binding.submit(action, env_ids=[4, 2])
    binding.publish([done], _step(1))
    _check(binding.take([done]), _step(1))
    untouched, again = binding.submit(action, env_ids=[4, 6])
    assert (untouched.episode, untouched.elapsed_steps, again.elapsed_steps) == (0, 1, 2)
    _finish(binding, [pending], action[1:])
    binding.publish([pending], _step(1))
    _check(binding.take([pending]), _step(1))


def test_wrong_ctrl_atomic_and_action_snapshot():
    binding = GymTransitionBinding(2, 1)
    action = np.array([[1], [2]], np.float32)
    tickets = binding.submit(action)
    action[1] = 1
    with pytest.raises(ValueError, match='ctrl'):
        _finish(binding, tickets, action)
    _finish(binding, tickets[::-1], np.array([[2], [1]], np.float32))


def test_reset_rejects_old_completion_and_old_transition():
    binding = GymTransitionBinding(3, 0)
    action = np.empty((3, 0), np.float32)
    old = binding.submit(action)
    _finish(binding, old[1:], action[1:])
    binding.reset([1, 0])
    fresh = binding.submit(action[:2], env_ids=[0, 1])
    assert [(row.env_id, row.episode, row.elapsed_steps) for row in fresh] == [(0, 1, 1), (1, 1, 1)]
    with pytest.raises(ValueError):
        _finish(binding, old[:1], action[:1])
    _finish(binding, fresh, action[:2])
    with pytest.raises(ValueError):
        binding.publish(old[1:], _step(1, 1))
    binding.publish((*fresh, old[2]), _step(1, 1, 1))
    _check(binding.take((*fresh, old[2])), _step(1, 1, 1))


def test_once_only_and_failed_take_is_atomic():
    binding = GymTransitionBinding(2, 1)
    action = np.zeros((2, 1), np.float32)
    tickets = binding.submit(action)
    _finish(binding, tickets, action)
    with pytest.raises(ValueError):
        binding.take(tickets)
    binding.publish(tickets, _step(1, 1))
    with pytest.raises(ValueError):
        binding.publish(tickets, _step(1, 1, value=99))
    with pytest.raises(ValueError):
        binding.take(tickets[:1] * 2)
    _check(binding.take(tickets[:1]), _step(1))
    with pytest.raises(ValueError):
        binding.take(tickets[::-1])
    _check(binding.take(tickets[1:]), (np.array([[8]], np.float32), np.array([-6], np.float32),
                                      np.array([False]), np.array([True]), {'elapsed_steps': np.array([1])}))


def test_foreign_ticket_same_counters():
    action = np.zeros((1, 2), np.float32)
    binding = GymTransitionBinding(1, 2)
    tickets = binding.submit(action)
    other = GymTransitionBinding(1, 2).submit(action)
    with pytest.raises(ValueError):
        _finish(binding, other, action)
    _finish(binding, tickets, action)


@pytest.mark.parametrize('ids', [[1, 1], [-1], [3], [True], [[0]]])
def test_invalid_ids(ids):
    binding = GymTransitionBinding(3, 1)
    with pytest.raises((TypeError, ValueError)):
        binding.submit(np.zeros((len(ids), 1), np.float32), env_ids=ids)
    tickets = binding.submit(np.zeros((3, 1), np.float32))
    assert [row.elapsed_steps for row in tickets] == [1, 1, 1]


@pytest.mark.parametrize('index', range(5))
def test_invalid_step_retry(index):
    binding = GymTransitionBinding(2, 1)
    action = np.zeros((2, 1), np.float32)
    tickets = binding.submit(action)
    _finish(binding, tickets, action)
    invalid = list(_step(1, 1))
    invalid[index] = (np.zeros((1, 2)), np.zeros(2), np.zeros(2, int), np.zeros((2, 1), bool),
                      {'elapsed_steps': np.ones(2, np.int32)})[index]
    with pytest.raises(ValueError):
        binding.publish(tickets, invalid)
    binding.publish(tickets, _step(1, 1))
    _check(binding.take(tickets), _step(1, 1))
