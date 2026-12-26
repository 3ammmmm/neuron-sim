"""Episode ownership against hand-counted events and independent C trajectories."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_episode_events import GymEpisodeEvents
from tests.support.cases.action_reset_joint_reference import XML, action_reset_joint_reference
from tests.support.cases.gym_batch_scenarios import Reset, episode_events, reference_frames, slide_model


@pytest.mark.parametrize("terminated", [False, True])
@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_simultaneous_causes(terminated, truncated, explicit):
    events = GymEpisodeEvents(1)
    result = events.step([0], [1], [terminated], [truncated], reset_ids=[0, 0] if explicit else [])
    assert result.terminated.tolist() == [terminated]
    assert result.truncated.tolist() == [truncated]
    assert result.accepted.all()
    assert events.generation.tolist() == [0]
    if not (terminated or truncated or explicit):
        assert not result.ends and not result.reset_ids.size
        return
    assert result.ends == ((0, 0, 1, terminated, truncated, explicit),)
    assert result.ends[0].reason == ("terminated" if terminated else "truncated" if truncated else "explicit_reset")
    assert result.reset_ids.tolist() == [0]


def test_delayed_partial_commit_and_replay():
    events = GymEpisodeEvents(3)
    first = events.step([0]*3, [1]*3, [True, False, False], [False, False, True])
    assert first.ends == ((0, 0, 1, True, False, False), (2, 0, 1, False, True, False))
    later = events.step([0]*3, [2]*3, [False]*3, [True, False, True], reset_ids=[2])
    assert later.accepted.all() and not later.ends
    assert later.truncated.tolist() == [True, False, True]
    assert later.reset_ids.tolist() == [0, 2]
    assert events.generation.tolist() == [0, 0, 0]
    assert events.commit_reset(first.generation, [2, 1, 2]).tolist() == [False, False, True]
    assert events.generation.tolist() == [0, 0, 1]
    mixed = events.step([0]*3, [2, 3, 1], [True]*3, [False]*3)
    assert mixed.accepted.tolist() == [False, True, False]
    assert mixed.ends == ((1, 0, 3, True, False, False),)
    assert mixed.reset_ids.tolist() == [0, 1]
    new = events.step(events.generation, [3, 3, 1], [False]*3, [True]*3)
    assert new.ends == ((2, 1, 1, False, True, False),)
    assert not events.commit_reset(first.generation, [2]).any()
    assert events.commit_reset(new.generation).all()
    assert events.generation.tolist() == [1, 1, 2]
    assert first.generation.tolist() == [0, 0, 0]
    assert first.reset_ids.tolist() == [0, 2]


def test_replayed_live_step_cannot_end_episode():
    events = GymEpisodeEvents(3)
    events.step([0]*3, [1]*3, [False]*3, [False]*3)
    replay = events.step([0, 0, 1], [1, 3, 2], [True]*3, [True]*3, reset_ids=None)
    assert not replay.accepted.any() and not replay.ends and not replay.reset_ids.size
    result = events.step([0]*3, [2]*3, [False]*3, [False]*3, reset_ids=[2, 0, 2])
    assert result.ends == ((0, 0, 2, False, False, True), (2, 0, 2, False, False, True))


def test_between_steps_and_detached_results():
    events = GymEpisodeEvents(2)
    assert not events.request_reset([0, 0], []).ends
    initial = events.request_reset([0, 0])
    assert initial.ends == ((0, 0, 0, False, False, True), (1, 0, 0, False, False, True))
    assert not events.request_reset([0, 0]).ends
    events.commit_reset(initial.generation)
    assert not events.request_reset(initial.generation).ends
    flags = np.array([False, True])
    result = events.step(events.generation, [1, 1], flags, flags[::-1])
    flags[:] = False
    assert result.terminated.tolist() == [False, True]
    assert result.truncated.tolist() == [True, False]
    result.generation[:] = 42
    result.reset_ids[:] = 0
    assert events.generation.tolist() == [1, 1]
    assert events.commit_reset([1, 1]).all()


@pytest.mark.parametrize("bad", [
    dict(generation=[0]), dict(generation=[0, -1]), dict(elapsed_steps=[1., 1.]),
    dict(elapsed_steps=np.array([1, 2**63], np.uint64)), dict(terminated=[0, 1]),
    dict(truncated=[[True], [False]]), dict(reset_ids=[0, 2]), dict(reset_ids=[-1]),
    dict(reset_ids=[True, 0]), dict(reset_ids=[1.5]),
])
def test_rejection_is_atomic(bad):
    events = GymEpisodeEvents(2)
    valid = dict(generation=[0, 0], elapsed_steps=[1, 1], terminated=[True, False], truncated=[False, False])
    with pytest.raises((ValueError, IndexError)):
        events.step(**(valid | bad))
    assert events.step(**valid).ends == ((0, 0, 1, True, False, False),)


@pytest.mark.parametrize("size,seed,limit", [(1, 7, 1), (4, 11, 3), (7, 19, None), (129, 1197, 3)])
def test_delayed_resets(size, seed, limit):
    model = slide_model()
    batch = GymBatch(model, size, max_episode_steps=limit, terminated=lambda state: state["qvel"][:, 0] > .0625)
    events = GymEpisodeEvents(size)
    generation = np.zeros(size, np.int64)
    previous = np.zeros(size, np.int64)
    pending = set()
    for event, state, elapsed in reference_frames(model, size, episode_events(size, seed)):
        if isinstance(event, Reset):
            if event.ids is None:
                batch.reset(**event.overrides)
                continue
            selected = set(event.ids)
            result = events.request_reset(generation, event.ids)
            assert result.ends == tuple((row, generation[row], previous[row], False, False, True)
                                        for row in sorted(selected - pending))
            assert result.reset_ids.tolist() == sorted(pending | selected)
            batch.reset(event.ids, **event.overrides)
            events.commit_reset(result.generation, event.ids)
            generation[event.ids] += 1
            pending -= selected
        else:
            _, _, terminated, truncated, info = batch.step(event)
            result = events.step(generation, info["elapsed_steps"], terminated, truncated)
            natural = state["qvel"][:, 0] > .0625
            timeout = np.zeros(size, bool) if limit is None else elapsed >= limit
            np.testing.assert_array_equal(result.terminated, natural, strict=True)
            np.testing.assert_array_equal(result.truncated, timeout, strict=True)
            ended = set(np.flatnonzero(natural | timeout))
            assert result.accepted.all()
            assert result.ends == tuple((row, generation[row], elapsed[row], natural[row], timeout[row], False)
                                        for row in sorted(ended - pending))
            pending |= ended
            assert result.reset_ids.tolist() == sorted(pending)
        previous = elapsed
        np.testing.assert_array_equal(events.generation, generation, strict=True)


@pytest.mark.parametrize("size,selections", [
    (1, [[0], [0]]), (7, [[], [], []]), (7, [[6, 0, 3], [3, 5], [0, 6]]),
    (7, [[2, 5, 6, 0, 1, 4, 3], [], [2]]), (129, [[128, 0], [127, 128, 4], [], [0, 127], [128]]),
])
def test_async_generations(size, selections):
    batch = GymBatch(XML, size, fields=("qpos", "qvel", "act_dot"),
                     terminated=lambda state: state["act_dot"][:, 0] > 20)
    events = GymEpisodeEvents(size)
    before = np.zeros(size, np.int64)
    order = np.roll(np.arange(size)[::-1], -1)
    inverse = np.argsort(order)
    for frame in action_reset_joint_reference(size, selections, np.float32):
        _, _, terminated, truncated, info = batch.step(frame.action[order])
        result = events.step(events.generation, info["elapsed_steps"], terminated, truncated)
        ids = frame.reset["env_ids"]
        rows = np.flatnonzero(np.isin(order, ids))
        assert result.reset_ids.tolist() == rows.tolist()
        assert result.ends == tuple((row, before[order[row]], frame.elapsed[order[row]], True, False, False)
                                    for row in rows)
        np.testing.assert_array_equal(events.generation, before[order], strict=True)
        take = np.argsort(inverse[ids])
        batch.reset(result.reset_ids, qpos=frame.reset["qpos"][take], qvel=frame.reset["qvel"][take])
        events.commit_reset(result.generation, result.reset_ids)
        np.testing.assert_array_equal(events.generation, frame.generation[order], strict=True)
        before = frame.generation
