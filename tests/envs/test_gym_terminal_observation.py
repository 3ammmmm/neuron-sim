"""Step/reset ownership against independent GymBatch and physical-tick ledgers."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_terminal_observation import publish_terminal_observations
from tests.support.cases.decimation_terminal_reference import scenario
from tests.support.cases.gym_batch_scenarios import Reset, episode_events, reference_frames, slide_model


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _state(state):
    return np.column_stack((state['qpos'], state['qvel']))


@pytest.mark.parametrize('nenv,limit', [(1, 1), (4, 3), (7, None), (9, 2), (129, 3)])
def test_gym_replay(nenv, limit):
    model = slide_model()
    batch = GymBatch(model, nenv, device='reference', max_episode_steps=limit,
                     terminated=lambda state: state['qvel'][:, 0] > 0.0625)
    frames = list(reference_frames(model, nenv, episode_events(nenv, 1197)))
    start = frames[0][0]
    batch.reset(start.ids, **start.overrides)
    history = []
    for index, (event, state, elapsed) in enumerate(frames[1:], 1):
        if isinstance(event, Reset):
            continue
        obs, _, terminated, truncated, _ = batch.step(event)
        done = state['qvel'][:, 0] > 0.0625
        timeout = np.zeros(nenv, bool) if limit is None else elapsed >= limit
        final_ids = np.flatnonzero(done | timeout)
        ids = np.empty(0, np.intp)
        initial = None
        expected = _state(state)
        if index + 1 < len(frames) and isinstance(frames[index + 1][0], Reset):
            reset, after, _ = frames[index + 1]
            ids = reset.ids
            initial = batch.reset(ids, **reset.overrides)[0][ids]
            expected = _state(after)
        result = publish_terminal_observations(obs, terminated, truncated, ids, initial)
        _equal(result.terminated, done)
        _equal(result.truncated, timeout)
        _equal(result.final_env_ids, final_ids)
        _equal(result.reset_env_ids, np.sort(ids))
        _equal(result.reset_observation, expected[np.sort(ids)])
        history.append((result, _state(state)[final_ids], expected))
        obs.fill(-100)
        if initial is not None:
            initial.fill(-200)
    for result, final, expected in history:
        _equal(result.final_observation, final)
        _equal(result.observation, expected)


@pytest.mark.parametrize('period', [1, 3, 4, 5])
def test_mid_control_period(period):
    logical = np.arange(129)[::-1]
    _, _, events = scenario(logical, period)
    history = []
    for event in events:
        before = event.advanced.qpos
        after = before if event.reset is None else event.reset.qpos
        ids = np.flatnonzero(event.terminal)[::-1]
        result = publish_terminal_observations(before, before[:, 0] > 0, np.zeros(len(logical), bool),
                                               ids, after[ids])
        history.append((result, before[event.terminal], after.copy()))
    for result, final, expected in history:
        _equal(result.final_observation, final)
        _equal(result.observation, expected)


def test_cross_batch_sources_and_repeated_ids():
    obs = np.arange(260 * 4, dtype=np.float32).reshape(260, 2, 2)[:, :, ::-1]
    initial = -obs[[1, 2, 3, 4]]
    rows = np.array([259, 127, 128, 0, 259, 256])
    done = np.isin(np.arange(260), [259, 128])
    timeout = np.isin(np.arange(260), [127, 128])
    result = publish_terminal_observations(obs, done, timeout, [259, 0, 128, 259], initial, env_ids=rows)
    _equal(result.env_ids, rows)
    _equal(result.request_index, np.array([3, -1, 2, 1, 3, -1]))
    _equal(result.final_env_ids, np.array([259, 127, 128, 259]))
    _equal(result.final_observation, obs[[259, 127, 128, 259]])
    _equal(result.reset_env_ids, np.array([259, 128, 0, 259]))
    _equal(result.reset_observation, initial[[3, 2, 1, 3]])
    _equal(result.observation, np.stack([initial[3], obs[127], initial[2], initial[1], initial[3], obs[256]]))
    rows.fill(0)
    done.fill(False)
    timeout.fill(False)
    result.observation.fill(42)
    assert result.env_ids[0] == 259 and result.terminated[2] and result.truncated[2]
    _equal(result.final_observation[0], obs[259])
    _equal(result.reset_observation[0], initial[3])


@pytest.mark.parametrize('rows', [None, [], [2, 0, 2]])
def test_full_reset_scalar_rows(rows):
    obs = np.array([3, 5, 7], np.float32)
    ids = np.arange(3) if rows is None else np.array(rows, np.intp)
    result = publish_terminal_observations(obs, [True, False, True], [False, True, True], None, -obs, env_ids=rows)
    _equal(result.final_observation, obs[ids])
    _equal(result.observation, -obs[ids])
    _equal(result.request_index, ids)


def test_object_snapshots_are_independent():
    obs = np.array([{'value': [1]}, {'value': [2]}], object)
    result = publish_terminal_observations(obs, [True, False], [False, False], [0], obs[1:])
    obs[0]['value'].clear()
    obs[1]['value'].clear()
    result.observation[0]['value'].clear()
    assert result.final_observation[0]['value'] == [1]
    assert result.reset_observation[0]['value'] == [2]


@pytest.mark.parametrize('ids,initial,error', [
    ([-1], [1], IndexError), ([2], [1], IndexError), ([True], [1], ValueError),
    ([1], None, ValueError), ([1], [1, 2], ValueError), ([0], [[1]], ValueError),
    ([0], np.ones(1, np.float64), ValueError),
])
def test_invalid_compact_rows(ids, initial, error):
    obs = np.array([1, 2], np.float32)
    if isinstance(initial, list):
        initial = np.array(initial, np.float32)
    with pytest.raises(error):
        publish_terminal_observations(obs, [True, False], [False, False], ids, initial)
    _equal(obs, np.array([1, 2], np.float32))


@pytest.mark.parametrize('done,timeout', [([1, 0], [False, False]), ([True, False], [[False], [True]]),
                                          ([True], [False, True])])
def test_invalid_end_flags(done, timeout):
    with pytest.raises(ValueError):
        publish_terminal_observations(np.zeros(2, np.float32), done, timeout)
