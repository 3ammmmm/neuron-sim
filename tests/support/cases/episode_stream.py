"""Continuous episode inputs and detached checkpoints for the episode-stream driver.

Step all rows, even while pending. A reset is a separate checkpoint, not
another control tick. Only initialisation and explicit resets consume words.
"""

from dataclasses import dataclass

import numpy as np

from tests.support.cases.gym_batch_scenarios import FIELDS, Reset, reference_frames, slide_model
from tests.io.randomization.test_env_random_stream import _scalar

LIMIT = 4
CHANNEL = 17


@dataclass(frozen=True)
class EpisodeScript:
    seed: int
    env_ids: np.ndarray
    starts: np.ndarray
    events: tuple
    width: int


def episode_script(nenv, seed=0, *, order=None, width=2):
    """Return physical-row actions and reset requests; order permutes stable owners."""
    if nenv < 1 or width < 1 or not 0 <= seed < 2**32:
        raise ValueError('expected a positive batch and draw width, and a uint32 seed')
    labels = np.arange(nenv) if order is None else np.asarray(order)
    if labels.dtype.kind not in 'iu' or not np.array_equal(np.sort(labels), np.arange(nenv)):
        raise ValueError('order must be a permutation')
    labels = labels.astype(np.intp)
    ids = (701 + 101 * labels).astype(np.uint32)
    starts = np.arange(nenv, dtype=np.uint64) * 37 + 13
    starts[:2] = [2**64 - 1, 2**32 - 1][:min(nenv, 2)]
    groups = labels % 4
    rng = np.random.default_rng(seed)
    events = [Reset(None, {})]
    pulses = {1: 0, 2: 1, 3: 0, 4: 2, 6: 3}
    resets = {2: [0], 3: [0, 1], 4: [3], 5: [2], 6: [3], 7: [0], 8: [1], 9: [2]}
    for tick in range(1, 11):
        action = np.zeros((nenv, 2), np.float32)
        action[groups == pulses.get(tick, -1), 0] = 8
        if tick in (2, 3, 5):
            action[groups == pulses[tick - 1], 0] = -8
        action[:, 1] = (rng.integers(1, 17, nenv)[labels] + 32 * tick) / 256
        if tick == 10:
            action.fill(0)
        events.append(action)
        if tick in resets:
            rows = np.flatnonzero(np.isin(groups, resets[tick]))[::-1]
            position = np.column_stack((labels[rows] + 1, np.full(len(rows), -tick)))
            events.append(Reset(rows, dict(qpos=position.astype(np.float32) / 16)))
    return EpisodeScript(int(seed), ids, starts[labels], tuple(events), width)


def episode_step_reference(inputs):
    """Reference for one slide_model step from the actual Sim.write inputs.

    Both orthogonal slides have unit mass and direct motors. The script uses
    dyadic values, so both Euler updates are exactly representable in float32.
    """
    velocity = inputs['qvel'] + inputs['ctrl'] / 8
    outputs = dict(qpos=inputs['qpos'] + velocity / 8, qvel=velocity,
                   ctrl=inputs['ctrl'].copy(), time=inputs['time'] + np.float32(.125))
    return outputs, {name: dict(kind='exact') for name in outputs}


def _block(script, row, episode):
    address = int(script.starts[row]) + episode * script.width
    return [_scalar(script.seed, int(script.env_ids[row]), episode, CHANNEL, address + offset)
            for offset in range(script.width)]


def episode_reference(script):
    """Yield full post-event snapshots. final_obs belongs to final_episode (-1 if absent)."""
    size = len(script.env_ids)
    episodes = np.zeros(size, np.uint32)
    final_episode = np.full(size, -1, np.int64)
    words = np.empty((size, script.width), np.uint32)
    next_words = np.empty_like(words)
    final_obs = np.zeros((size, 7), np.float32)
    for event, state, elapsed in reference_frames(slide_model(), size, script.events):
        obs = np.column_stack([state[name] for name in FIELDS])
        reset = isinstance(event, Reset)
        if reset:
            rows = range(size) if event.ids is None else event.ids
            if event.ids is not None:
                episodes[rows] += 1
            for row in rows:
                number = int(episodes[row])
                words[row] = _block(script, row, number)
                next_words[row] = _block(script, row, number + 1)
        terminated = (state['qvel'][:, 0] > .75) & (not reset)
        truncated = (elapsed >= LIMIT) & (not reset)
        ended = (terminated | truncated) & (final_episode != episodes)
        final_obs[ended] = obs[ended]
        final_episode[ended] = episodes[ended]
        pending = final_episode == episodes
        counts = script.starts + (episodes.astype(np.uint64) + 1) * script.width
        yield dict(env_ids=script.env_ids.copy(), episodes=episodes.copy(), elapsed=elapsed,
                   terminated=terminated, truncated=truncated, pending=pending, obs=obs,
                   final_obs=final_obs.copy(), final_episode=final_episode.copy(),
                   ctrl=state['ctrl'], action_valid=(elapsed > 0) & ~pending,
                   counts=counts, words=words.copy(), next_words=next_words.copy())


def check_episode_trace(script, trace):
    """Check retained snapshots after the last write, including shapes and dtypes."""
    snapshots = list(trace)
    assert len(snapshots) == len(script.events), 'event count'
    for index, (actual, expected) in enumerate(zip(snapshots, episode_reference(script), strict=True)):
        assert actual.keys() == expected.keys(), f'event {index}: fields'
        for name, target in expected.items():
            np.testing.assert_array_equal(actual[name], target, strict=True, err_msg=f'event {index}: {name}')
