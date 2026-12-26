"""Replayable GymBatch sequences. The current single-step runner sees only the first physics step."""

from copy import deepcopy
from dataclasses import dataclass
from functools import partial

import numpy as np

from neuron_sim.envs.gym_batch import GymBatch
from tests.support.cases.gym_batch_scenarios import FIELDS, Reset, episode_events, reference_frames, slide_model

LIMIT = 3


@dataclass(frozen=True)
class Frame:
    tick: int
    event: Reset | np.ndarray
    episode: np.ndarray
    state: dict
    result: tuple


def _events(nenv, seed):
    for event in episode_events(nenv, seed):
        if isinstance(event, np.ndarray):
            event[:, 1] += np.arange(nenv, dtype=np.float32) / 2048
        yield event


def frames(nenv, seed):
    """Initial reset, then separate step and optional reset frames at each physical tick."""
    episode = np.zeros(nenv, np.int64)
    tick = 0
    for event, state, elapsed in reference_frames(slide_model(), nenv, _events(nenv, seed)):
        obs = np.column_stack((state['qpos'], state['qvel'], state['ctrl'], state['time']))
        info = {'elapsed_steps': elapsed}
        if isinstance(event, Reset):
            if event.ids is not None:
                episode[event.ids] += 1
            result = obs, info
        else:
            tick += 1
            reward = state['qvel'][:, 1] - event[:, 1]
            result = obs, reward, state['qvel'][:, 0] > 1 / 16, elapsed >= LIMIT, info
        yield Frame(tick, event, episode.copy(), state, result)


def rebuild(nenv, device='reference'):
    """Fresh adapter; apply the first frame's full reset before taking any steps."""
    return GymBatch(slide_model(), nenv, device=device, fields=FIELDS, max_episode_steps=LIMIT,
                    observation=lambda state: np.concatenate([state[key].reshape(nenv, -1) for key in FIELDS], axis=1),
                    reward=lambda state: state['qvel'][:, 1] - state['ctrl'][:, 1],
                    terminated=lambda state: state['qvel'][:, 0] > 0.0625)


def compare_frame(frame, result, state, episode):
    """Compare a public return tuple, Sim.read snapshot and caller's per-row generation ledger."""
    def check(name, actual, expected):
        np.testing.assert_array_equal(actual, expected, strict=True, err_msg=f'tick {frame.tick}: {name}')

    check('episode', episode, frame.episode)
    if not isinstance(frame.event, Reset):
        check('action', state['ctrl'], frame.event)
    for name in FIELDS:
        check(name, state[name], frame.state[name])
    labels = ('observation',)
    if not isinstance(frame.event, Reset):
        labels += ('reward', 'terminated', 'truncated')
    for name, actual, expected in zip(labels, result[:-1], frame.result[:-1], strict=True):
        check(name, actual, expected)
    check('elapsed_steps', result[-1]['elapsed_steps'], frame.result[-1]['elapsed_steps'])


def replay(batch, sequence):
    """Return public snapshots, checking again after later resets and writes."""
    history = []
    episode = np.zeros(batch.nenv, np.int64)
    for frame in sequence:
        event = deepcopy(frame.event)
        if isinstance(event, Reset):
            result = batch.reset(event.ids, **event.overrides)
            if event.ids is not None:
                episode += result[-1]['elapsed_steps'] == 0
        else:
            entry = batch.sim.read('qpos', 'qvel', 'time')
            expected, _ = _physics_step(dict(**entry, ctrl=frame.event))
            result = batch.step(event)
        sample = frame, result, batch.sim.read(*FIELDS), episode.copy()
        if not isinstance(event, Reset):
            for name in ('ctrl', 'qpos', 'qvel', 'time'):
                label = 'action' if name == 'ctrl' else name
                np.testing.assert_array_equal(sample[2][name], expected[name], strict=True,
                                              err_msg=f'tick {frame.tick}: {label} from entry')
        compare_frame(*sample)
        history.append(sample)
    for sample in history:
        compare_frame(*sample)
    return history


def _physics_step(inputs):
    velocity = inputs['qvel'] + inputs['ctrl'] / 8
    state = dict(qpos=inputs['qpos'] + velocity / 8, qvel=velocity, ctrl=inputs['ctrl'].copy(),
                 time=inputs['time'] + 0.125)
    return state, {name: {'kind': 'exact'} for name in state}


def cases(capability, seed):
    """Use rebuild(), frames() and compare_frame for the full trajectory, not Sim.step alone."""
    for nenv in (128, 129):
        events = _events(nenv, seed)
        initial = next(events)
        inputs = dict(**initial.overrides, ctrl=next(events), time=np.zeros(nenv, np.float32))
        yield dict(name=f'gym_sequence_{nenv}', capability=capability, nenv=nenv, source=slide_model(),
                   inputs=inputs, outputs=FIELDS, reference=_physics_step,
                   segments=['integrate_euler'], models={'integrate_euler': 'quadratic_frictionloss'},
                   rebuild=partial(rebuild, nenv), frames=partial(frames, nenv, seed), compare_frame=compare_frame)
