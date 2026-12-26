"""Check both sides of explicit GymBatch resets against independent trajectories."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_episode_transition import GymEpisodeTransition
from tests.support.cases import action_reset_joint_reference as joint
from tests.support.cases.decimation_terminal_reference import MODEL, restart, scenario
from tests.support.cases.gym_batch_scenarios import FIELDS, Reset, episode_events, reference_frames, slide_model


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


def _check(result, obs, reward, terminated, truncated, elapsed, next_obs, next_elapsed):
    returned, paid, done, timeout, info = result.step
    following, next_info = result.next_state
    assert info.keys() == next_info.keys() == {"elapsed_steps"}
    _equal(returned, obs)
    _equal(paid, reward)
    _equal(done, terminated)
    _equal(timeout, truncated)
    _equal(info["elapsed_steps"], elapsed)
    _equal(following, next_obs)
    _equal(next_info["elapsed_steps"], next_elapsed)
    ended = [row for row in range(len(obs)) if terminated[row] or truncated[row]]
    _equal(result.final_env_ids, np.array(ended, np.intp))
    _equal(result.final_observation, obs[ended])


def _observe(state):
    return np.column_stack([state[name] for name in FIELDS])


@pytest.mark.parametrize("nenv,seed,limit", [(1, 7, 1), (4, 11, 3), (7, 19, None), (9, 23, 2), (129, 1197, 3)])
def test_batch_scenarios(nenv, seed, limit):
    model = slide_model()
    batch = GymBatch(model, nenv, fields=FIELDS, observation=_observe, max_episode_steps=limit,
                     reward=lambda state: state["qvel"][:, 1] - state["ctrl"][:, 1],
                     terminated=lambda state: state["qvel"][:, 0] > 0.0625)
    frames = list(reference_frames(model, nenv, episode_events(nenv, seed)))
    initial = frames[0][0]
    batch.reset(initial.ids, **initial.overrides)
    history = []
    for index, (action, state, elapsed) in enumerate(frames[1:], 1):
        if isinstance(action, Reset):
            continue
        capture = GymEpisodeTransition(batch.step(action))
        if index + 1 < len(frames) and isinstance(frames[index + 1][0], Reset):
            request, after, steps = frames[index + 1]
            result = capture.finish(request.ids, batch.reset(request.ids, **request.overrides))
        else:
            after, steps = state, elapsed
            result = capture.finish()
        timeout = np.zeros(nenv, bool) if limit is None else elapsed >= limit
        history.append((result, _observe(state), state["qvel"][:, 1] - action[:, 1],
                        state["qvel"][:, 0] > 0.0625, timeout, elapsed, _observe(after), steps))
    for expected in history:
        _check(*expected)


@pytest.mark.parametrize("nenv,selections", [(1, [[0], [0]]), (7, [[6, 0, 4], [4, 1]]), (129, [[128, 1], [], [1]])])
def test_consecutive_resets(nenv, selections):
    def observe(state):
        return np.column_stack((state["ctrl"], state["time"]))

    batch = GymBatch(joint.XML, nenv, fields=joint.FIELDS, observation=observe,
                     terminated=lambda state: state["act_dot"][:, 0] > 20)
    for frame in joint.action_reset_joint_reference(nenv, selections, np.float32):
        capture = GymEpisodeTransition(batch.step(frame.action))
        ids = frame.reset["env_ids"]
        result = capture.finish(ids, batch.reset(**frame.reset))
        done = np.isin(np.arange(nenv), ids)
        _check(result, observe(frame.terminal).astype(np.float32), np.zeros(nenv, np.float32), done,
               np.zeros(nenv, bool), frame.elapsed, observe(frame.after).astype(np.float32),
               np.where(done, 0, frame.elapsed))


@pytest.mark.parametrize("nenv,decimation", [(4, 1), (7, 3), (9, 4), (129, 5)])
def test_mid_period_terminal(nenv, decimation):
    logical = np.random.default_rng(1180).permutation(nenv)
    initial, actions, events = scenario(logical, decimation)
    batch = GymBatch(MODEL, nenv, terminated=lambda state: state["qpos"][:, 0] > 0)
    batch.reset(qpos=initial.qpos, qvel=initial.qvel)
    for event in events:
        action = actions[np.arange(nenv), event.count - 1, None]
        capture = GymEpisodeTransition(batch.step(action))
        ids = np.flatnonzero(event.terminal)[::-1]
        reset = batch.reset(ids, qpos=restart(logical[ids])) if ids.size else None
        result = capture.finish(ids, reset)
        before = event.advanced
        after = event.reset or before
        _check(result, np.column_stack((before.qpos, before.qvel)), np.zeros(nenv, np.float32), event.terminal,
               np.zeros(nenv, bool), before.elapsed, np.column_stack((after.qpos, after.qvel)), after.elapsed)


def _step(obs):
    return (obs, np.arange(5, dtype=np.float32), np.array([True, False, True, False, False]),
            np.array([False, False, True, False, True]), {"elapsed_steps": np.arange(1, 6, dtype=np.int64)})


@pytest.mark.parametrize("ids,rows", [([], []), ([4, 0], [0, 4]), ([2, 2, 0], [0, 2]), (None, list(range(5)))])
@pytest.mark.parametrize("shape", [(5,), (5, 2, 3)])
def test_independent_snapshots(ids, rows, shape):
    source = np.arange(np.prod(shape) * 2, dtype=np.float32)[::2].reshape(shape)
    obs = source.copy()
    step = _step(source)
    capture = GymEpisodeTransition(step)
    for values in (*step[:4], step[4]["elapsed_steps"]):
        values.fill(0)
    reset_obs = obs + 100
    reset_steps = np.full(5, 999, np.int64)
    reset_steps[rows] = 0
    result = capture.finish(ids, (reset_obs, {"elapsed_steps": reset_steps}))
    reset_obs.fill(-1)
    reset_steps.fill(-1)
    expected = obs.copy()
    expected[rows] += 100
    elapsed = np.arange(1, 6, dtype=np.int64)
    elapsed[rows] = 0
    _check(result, obs, np.arange(5, dtype=np.float32), np.array([True, False, True, False, False]),
           np.array([False, False, True, False, True]), np.arange(1, 6, dtype=np.int64), expected, elapsed)
    result.next_state[0].fill(-2)
    result.next_state[1]["elapsed_steps"].fill(-2)
    _equal(result.step[0], obs)
    _equal(result.step[4]["elapsed_steps"], np.arange(1, 6, dtype=np.int64))
    result.step[0].fill(-3)
    _equal(result.final_observation, obs[[0, 2, 4]])


def test_nested_observation_ownership():
    obs = np.array([{"row": row} for row in range(5)], dtype=object)
    capture = GymEpisodeTransition(_step(obs))
    obs[0]["row"] = 10
    reset = obs.copy(), {"elapsed_steps": np.zeros(5, np.int64)}
    result = capture.finish([0], reset)
    obs[0]["row"] = 20
    result.next_state[0][2]["row"] = 30
    result.final_observation[0]["row"] = 40
    assert result.next_state[0][0] == {"row": 10}
    assert result.step[0][0] == {"row": 0}
    assert result.step[0][2] == {"row": 2}
    assert result.final_observation[1] == {"row": 2}


def test_consume_once():
    capture = GymEpisodeTransition(_step(np.arange(5)))
    result = capture.finish([2, 2], (np.arange(5) + 10, {"elapsed_steps": np.zeros(5, np.int64)}))
    _equal(result.final_env_ids, np.array([0, 2, 4], np.intp))
    with pytest.raises(RuntimeError, match="consumed"):
        capture.finish()


@pytest.mark.parametrize("ids,error", [([-1], IndexError), ([5], IndexError), ([True], TypeError),
                                       ([[1]], TypeError), ([1.5], TypeError), ([2], ValueError)])
def test_invalid_selection_does_not_consume(ids, error):
    capture = GymEpisodeTransition(_step(np.arange(5)))
    with pytest.raises(error):
        capture.finish(ids)
    _equal(capture.finish().final_observation, np.array([0, 2, 4]))


@pytest.mark.parametrize("obs,steps", [(np.arange(1), np.zeros(5, np.int64)), (np.arange(5.0), np.zeros(5, np.int64)),
                                       (np.arange(5), np.zeros(1, np.int64)), (np.arange(5), np.ones(5, np.int64))])
def test_invalid_reset_snapshot(obs, steps):
    capture = GymEpisodeTransition(_step(np.arange(5)))
    with pytest.raises(ValueError):
        capture.finish([4], (obs, {"elapsed_steps": steps}))
    _equal(capture.finish().next_state[0], np.arange(5))
