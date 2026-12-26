"""Replay the same stable-ID episodes through three float32 reference interfaces."""

import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.sim import Sim
from neuron_sim.actuation.core.actuation import reference as actuation
from tests.support.cases import randomization_step_reference as randomization
from tests.support.cases.action_reset_joint_reference import FIELDS, XML, action_reset_joint_reference
from tests.support.cases.randomization_step_reference import SEED, initial_history, redraw
from tests.io.randomization.test_env_random_stream import _scalar


def _episode_obs(state):
    return np.column_stack([state[name] for name in FIELDS])


def _episode_done(state):
    return state['act_dot'][:, 0] > 20


def _check_episode_state(actual, reference, order):
    for name, value in actual.items():
        expected = reference[name][order]
        assert value.dtype == np.float32 and value.shape == expected.shape, name
        if name in ('ctrl', 'time', 'act', 'act_dot'):
            np.testing.assert_array_equal(value, expected, err_msg=name)
        else:
            np.testing.assert_allclose(value, expected, rtol=16 * np.finfo(np.float32).eps,
                                       atol=16 * np.finfo(np.float32).eps, equal_nan=False, err_msg=name)


def _check_episode_view(api, live):
    if isinstance(api, Scene):
        view = api.get_entity('slider').get_joint_state()
    else:
        api.refresh()
        view = dict(qpos=api.joint_pos, qvel=api.joint_vel, time=api.time)
    for name, value in view.items():
        np.testing.assert_array_equal(value, live[name], strict=True, err_msg=name)


def _episode_step(api, command, elapsed):
    if isinstance(api, GymBatch):
        obs, _, done, truncated, info = api.step(command)
        np.testing.assert_array_equal(info['elapsed_steps'], elapsed, strict=True)
        np.testing.assert_array_equal(truncated, np.zeros_like(done), strict=True)
        live = api.sim.read(*FIELDS)
        np.testing.assert_array_equal(obs, _episode_obs(live), strict=True)
        return live, done, obs
    if isinstance(api, Scene):
        api.set_controls({'slider': command})
    else:
        previous = api.sim.read('ctrl')['ctrl']
        api.set_control(command)
        np.testing.assert_array_equal(api.ctrl, command, strict=True)
        np.testing.assert_array_equal(api.sim.read('ctrl')['ctrl'], previous, strict=True)
        api.write_data_to_sim()
    api.step()
    live = api.sim.read(*FIELDS)
    _check_episode_view(api, live)
    return live, _episode_done(live), None


def _episode_reset(api, request, elapsed):
    if isinstance(api, GymBatch):
        obs, info = api.reset(**request)
        np.testing.assert_array_equal(info['elapsed_steps'], elapsed, strict=True)
        live = api.sim.read(*FIELDS)
        np.testing.assert_array_equal(obs, _episode_obs(live), strict=True)
    else:
        api.sim.reset(**request)
        live = api.sim.read(*FIELDS)
        _check_episode_view(api, live)
    return live


def _check_episode_stream(history, starts, resets):
    ids = history['env_ids'].tolist()
    episodes = np.array([sum(identity in batch for batch in resets) for identity in ids], np.uint32)
    addresses = [starts[identity] + 2 * int(number) for identity, number in zip(ids, episodes, strict=True)]
    counts = np.array([(address + 2) % 2**64 for address in addresses], np.uint64)
    left = np.array([1 + (_scalar(SEED, identity, int(number), 17, address) >> 8) / 2**23
                     for identity, number, address in zip(ids, episodes, addresses, strict=True)], np.float32)
    for name, expected in dict(episodes=episodes, counts=counts, params=np.column_stack((left, 4 - left))).items():
        np.testing.assert_array_equal(history[name], expected, strict=True, err_msg=name)


def _replay_async_episodes(interface, size, selections, monkeypatch):
    source = XML.replace('<body>', '<body name="slider">')
    if interface is GymBatch:
        api = GymBatch(source, size, fields=FIELDS, observation=_episode_obs, terminated=_episode_done)
    else:
        api = interface(source, size)
    identities = np.arange(size, dtype=np.uint32) * 101 + 701
    canonical = {identity: index for index, identity in enumerate(identities.tolist())}
    order = np.roll(np.arange(size)[::-1], -1)
    rows = {identity: row for row, identity in enumerate(identities[order].tolist())}
    starts = {identity: (2**64 - 3 if index == 0 else 2**32 - 2 + 7 * index)
              for identity, index in canonical.items()}
    counts = np.array(list(starts.values()), np.uint64)
    history = initial_history(identities, np.zeros(size, np.uint32), counts, np.float32)
    history = redraw(history, np.ones(size, bool))
    resets = []
    reads = []
    submissions = []
    run = actuation.run
    write = api.sim.write

    def submit(env_ids=None, **fields):
        if 'ctrl' in fields:
            submissions.append(fields['ctrl'].copy())
        return write(env_ids, **fields)

    def capture(model, data):
        reads.append({name: getattr(data, name).copy() for name in FIELDS})
        return run(model, data)

    monkeypatch.setattr(actuation, 'run', capture)
    monkeypatch.setattr(api.sim, 'write', submit)
    # GymBatch runs the rows it resets forward on their own; the other interfaces reset through Sim.reset alone.
    frames = action_reset_joint_reference(size, selections, np.float32, forward=interface is GymBatch)
    previous = api.sim.read(*FIELDS)
    for index, frame in enumerate(frames):
        _check_episode_stream(history, starts, resets)
        packet = np.roll(np.argsort(history['params'][:, 0]), index)
        history = {name: value[packet] for name, value in history.items()}
        ids = history['env_ids'].tolist()
        src = [canonical[identity] for identity in ids]
        dst = np.array([rows[identity] for identity in ids])
        command = np.empty_like(frame.action)
        command[dst] = frame.action[src]
        terminal, done, obs = _episode_step(api, command, frame.elapsed[order])
        assert len(submissions) == index + 1, 'control submission count'
        np.testing.assert_array_equal(submissions[-1], frame.action[order], strict=True)
        assert len(reads) == index + 1, 'drive consumption count'
        _check_episode_state(reads[-1], frame.entry, order)
        for name in FIELDS:
            if name != 'ctrl':
                np.testing.assert_array_equal(reads[-1][name], previous[name], strict=True, err_msg=name)
        _check_episode_state(terminal, frame.terminal, order)
        targets = frame.reset['env_ids']
        np.testing.assert_array_equal(done, np.isin(order, targets), strict=True)
        selected = done[dst]
        request_rows = dst[selected]
        slots = {identity: slot for slot, identity in enumerate(identities[targets].tolist())}
        take = [slots[identity] for identity in history['env_ids'][selected].tolist()]
        request = dict(env_ids=request_rows, qpos=frame.reset['qpos'][take], qvel=frame.reset['qvel'][take])
        mark = len(reads)
        previous = _episode_reset(api, request, np.where(done, 0, frame.elapsed[order]))
        forwarded = reads[mark:]
        del reads[mark:]
        if interface is GymBatch and request_rows.size:
            # One forward of the reset rows alone, in row order, from their new state.
            assert len(forwarded) == 1, 'reset forward count'
            rows_reset = np.sort(request_rows)
            for name in ('qpos', 'qvel', 'ctrl', 'time'):
                np.testing.assert_array_equal(forwarded[0][name], previous[name][rows_reset], strict=True,
                                              err_msg=name)
        else:
            assert not forwarded, 'reset forward count'
        _check_episode_state(previous, frame.after, order)
        for name in FIELDS:
            np.testing.assert_array_equal(previous[name][~done], terminal[name][~done], err_msg=name)
            np.testing.assert_array_equal(previous[name][done], frame.after[name][order][done], err_msg=name)
        if obs is not None:
            np.testing.assert_array_equal(obs, _episode_obs(terminal), strict=True)
        resets.append(set(identities[targets].tolist()))
        restarted = previous['time'][dst] == 0
        np.testing.assert_array_equal(restarted, selected, strict=True)
        history['episodes'][restarted] += 1
        history = redraw(history, restarted)
        np.testing.assert_array_equal(history['episodes'], frame.generation[src])
    _check_episode_stream(history, starts, resets)
    assert len(reads) == len(submissions) == len(frames)


@pytest.mark.parametrize('interface', [GymBatch, Scene, JointBackend])
@pytest.mark.parametrize('size,selections', [
    (1, [[0], [0]]), (7, [[], [], []]), (7, [[4], [1], [], [4]]),
    (7, [[6, 0, 3], [3, 5], [0, 6]]), (7, [[2, 5, 6, 0, 1, 4, 3], [], [2]]),
    (129, [[128, 0], [127, 128, 4], [], [0, 127], [128]]),
])
def test_async_episode_history(interface, size, selections, monkeypatch):
    _replay_async_episodes(interface, size, selections, monkeypatch)


def test_reject_batch_activation_clear(monkeypatch):
    reset = Sim.reset

    def clear_all(sim, env_ids=None, **fields):
        reset(sim, env_ids, **fields)
        if env_ids is not None and len(env_ids):
            sim.write(act=np.zeros_like(sim.read('act')['act']))

    monkeypatch.setattr(Sim, 'reset', clear_all)
    with pytest.raises(AssertionError, match='\nact\n'):
        _replay_async_episodes(Scene, 7, [[4]], monkeypatch)


def test_reject_neighbor_stream_address(monkeypatch):
    stream = randomization.env_random_stream

    def shifted(seed, ids, episodes, channel, counts, **options):
        words, unit, advanced = stream(seed, ids, episodes, channel, counts, **options)
        if episodes.any():
            words, unit, _ = stream(seed, ids, episodes, channel, np.roll(counts, 1), **options)
        return words, unit, advanced

    monkeypatch.setattr(randomization, 'env_random_stream', shifted)
    with pytest.raises(AssertionError, match='params'):
        _replay_async_episodes(GymBatch, 7, [[4]], monkeypatch)


def test_reject_repeated_first_action(monkeypatch):
    step = JointBackend.step

    def repeat(backend):
        first = backend.time == 0
        step(backend)
        if first.any() and not first.all():
            step(backend)

    monkeypatch.setattr(JointBackend, 'step', repeat)
    with pytest.raises(AssertionError, match='drive consumption count'):
        _replay_async_episodes(JointBackend, 7, [[4]], monkeypatch)
