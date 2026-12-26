"""Continuous public reference replays against independent MuJoCo episodes."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from tests.support.cases.gym_batch_scenarios import FIELDS, Reset, episode_events, reference_frames, slide_model

CASES = [(1, 7, 1), (4, 11, 3), (7, 19, None), (9, 23, 2), (129, 1197, 3)]


def _check_state(sim, expected, ids=None):
    actual = sim.read(*FIELDS, env_ids=ids)
    for name, values in expected.items():
        target = values if ids is None else values[ids]
        np.testing.assert_array_equal(actual[name], target, strict=True, err_msg=name)


def _check_step():
    trace = launcher.last_run()
    assert (trace["device"], trace["nstep"], trace["steps"][-1]["segment"]) == ("reference", 1, "integrate_euler")


@pytest.mark.parametrize("nenv,seed", [(nenv, seed) for nenv, seed, _ in CASES])
def test_public_sim_replay(nenv, seed):
    model = slide_model()
    sim = Sim(model, nenv, device="reference")
    for event, state, _ in reference_frames(model, nenv, episode_events(nenv, seed)):
        if isinstance(event, Reset):
            sim.reset(event.ids, **event.overrides)
            _check_state(sim, state, event.ids)
        else:
            sim.write(ctrl=event.copy())
            np.testing.assert_array_equal(sim.read("ctrl")["ctrl"], event, strict=True)
            sim.step()
            _check_step()
        _check_state(sim, state)


def _replay_batch(nenv, seed, limit):
    model = slide_model()
    batch = GymBatch(model, nenv, device="reference", fields=FIELDS, max_episode_steps=limit,
                     observation=lambda state: np.column_stack([state[name] for name in FIELDS]),
                     reward=lambda state: state["qvel"][:, 1] - state["ctrl"][:, 1],
                     terminated=lambda state: state["qvel"][:, 0] > 0.0625)
    assert (batch.nenv, batch.action_width) == (nenv, model.nu)
    history = []
    endings = set()
    for event, state, elapsed in reference_frames(model, nenv, episode_events(nenv, seed)):
        expected = np.column_stack((state["qpos"], state["qvel"], state["ctrl"], state["time"]))
        if isinstance(event, Reset):
            obs, info = batch.reset(event.ids, **event.overrides)
        else:
            obs, reward, terminated, truncated, info = batch.step(event.copy())
            _check_step()
            done = expected[:, 2] > 0.0625
            timeout = np.zeros(nenv, bool) if limit is None else elapsed >= limit
            np.testing.assert_array_equal(reward, expected[:, 3] - event[:, 1], strict=True)
            np.testing.assert_array_equal(terminated, done, strict=True, err_msg="terminated")
            np.testing.assert_array_equal(truncated, timeout, strict=True, err_msg="truncated")
            endings.update(zip(done, timeout, strict=True))
        _check_state(batch.sim, state)
        np.testing.assert_array_equal(obs, expected, strict=True)
        np.testing.assert_array_equal(info["elapsed_steps"], elapsed, strict=True)
        history.append((obs, info, expected, elapsed))

    for obs, info, expected, elapsed in history:
        np.testing.assert_array_equal(obs, expected, strict=True, err_msg="saved observation")
        np.testing.assert_array_equal(info["elapsed_steps"], elapsed, strict=True)
    return endings


@pytest.mark.parametrize("nenv,seed,limit", CASES)
def test_episode_boundaries(nenv, seed, limit):
    endings = _replay_batch(nenv, seed, limit)
    if limit == 3:
        assert endings == {(False, False), (True, False), (False, True), (True, True)}


def test_detect_swapped_endings(monkeypatch):
    step = GymBatch.step

    def swapped(batch, action):
        obs, reward, done, timeout, info = step(batch, action)
        return obs, reward, timeout, done, info

    monkeypatch.setattr(GymBatch, "step", swapped)
    with pytest.raises(AssertionError, match="terminated"):
        _replay_batch(4, 11, 3)


def test_detect_overwritten_final_frame(monkeypatch):
    step, reset = GymBatch.step, GymBatch.reset
    last = None

    def remember(batch, action):
        nonlocal last
        result = step(batch, action)
        last = result[0]
        return result

    def overwrite(batch, ids, **kwargs):
        obs, info = reset(batch, ids, **kwargs)
        if last is not None:
            last[ids] = obs[ids]
        return obs, info

    monkeypatch.setattr(GymBatch, "step", remember)
    monkeypatch.setattr(GymBatch, "reset", overwrite)
    with pytest.raises(AssertionError, match="saved observation"):
        _replay_batch(4, 11, 3)


def test_detect_whole_batch_reset(monkeypatch):
    reset = GymBatch.reset

    def clear_all(batch, ids, **kwargs):
        if ids is not None:
            batch.sim.reset()
        return reset(batch, ids, **kwargs)

    monkeypatch.setattr(GymBatch, "reset", clear_all)
    with pytest.raises(AssertionError, match="qpos"):
        _replay_batch(4, 11, 3)
