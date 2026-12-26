"""Resident GymStep publication, reset boundaries and rejected transactions."""

from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.state import step_batch_views as views
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.sim import Sim
from tests.support.cases.gym_batch_scenarios import FIELDS, slide_model
from tests.support.extension_case_runner import measure

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def resident():
    batch = GymStep(slide_model(), 129, 'trn', fields=FIELDS, max_episode_steps=3,
                    reward=lambda state: state['qvel'][:, 1] - state['ctrl'][:, 1],
                    terminated=lambda state: state['qvel'][:, 0] > 1 / 16)
    batch.step(np.zeros((129, 2), np.float32))
    return batch


@pytest.fixture
def env(resident):
    resident.reset()
    return resident


def action():
    ctrl = np.zeros((129, 2), np.float32)
    ctrl[[0, 128], 0] = 1
    ctrl[:, 1] = np.arange(129) / 128
    return ctrl


def snapshot(env):
    frame = views.snapshot(env.sim)
    return dict(**env.sim.read(*FIELDS), generation=frame.generation, frame=frame.frame,
                published=frame.data.qpos, elapsed=env._elapsed.copy())


def unchanged(env, before):
    for name, actual in snapshot(env).items():
        assert_array_equal(actual, before[name], strict=True, err_msg=name)


def test_autoreset_final_frame(env):
    ctrl = action()
    previous = views.snapshot(env.sim)
    step = Sim.step
    samples = []

    def measured(sim):
        with patch.object(Sim, 'step', step):
            samples.append(measure(sim, env.nenv, ('actuation', 'integrate_euler')))

    with patch.object(Sim, 'step', measured):
        obs, reward, terminated, truncated, info = env.step(ctrl, autoreset=True)
    sample, = samples
    segments = [item['segment'] for item in sample['plan']['steps']]
    assert segments.count('integrate_euler') == 1 and segments[-1].startswith('views_batch_view_step_')
    done = ctrl[:, 0] > 0
    final = np.column_stack((ctrl / 64, ctrl / 8))
    assert_array_equal(info['final_observation'], final, strict=True)
    assert_array_equal(info['final_elapsed_steps'], np.ones(129, np.int64), strict=True)
    assert_array_equal(info['_final_observation'], done)
    assert_array_equal(reward, ctrl[:, 1] * (-7 / 8))
    assert_array_equal(terminated, done)
    assert not truncated.any()
    final[done] = 0
    assert_array_equal(obs, final)
    assert_array_equal(info['elapsed_steps'], (~done).astype(np.int64))
    current = views.snapshot(env.sim)
    assert_array_equal(current.generation, previous.generation + done)
    assert_array_equal(current.frame, info['elapsed_steps'])
    assert_array_equal(current.data.qpos, obs[:, :2])


def test_simultaneous_flags(env):
    zeros = np.zeros_like(action())
    env.step(zeros)
    env.step(zeros)
    obs, _, terminated, truncated, info = env.step(action(), autoreset=True)
    assert_array_equal(terminated, action()[:, 0] > 0)
    assert truncated.all() and info['_final_observation'].all()
    assert np.all(info['final_elapsed_steps'] == 3)
    assert not obs.any() and not info['elapsed_steps'].any()


def test_keyframe_then_empty(env):
    env.step(action())
    before = snapshot(env)
    ids = np.arange(128, -1, -2)
    obs, info = env.reset(ids, keyframe=0)
    expected = np.column_stack((before['qpos'], before['qvel']))
    expected[ids] = [-2, 3, 0, -0.5]
    assert_array_equal(obs, expected)
    assert_array_equal(info['elapsed_steps'], np.arange(129) % 2)
    saved = snapshot(env)
    env.reset([])
    unchanged(env, saved)


def test_duplicate_rejected(env):
    env.step(action())
    before = snapshot(env)
    with pytest.raises(ValueError, match='duplicate'):
        env.reset([128, 0, 128])
    unchanged(env, before)


def test_bad_reward_rollback(env, monkeypatch):
    env.step(action())
    before = snapshot(env)
    with monkeypatch.context() as patch:
        patch.setattr(env, '_reward', lambda state: state['qvel'])
        with pytest.raises(ValueError, match='reward must have shape'):
            env.step(-action(), autoreset=True)
    unchanged(env, before)
    obs, _, _, _, info = env.step(-action())
    assert_array_equal(obs[:, :2], before['qpos'])
    assert not obs[:, 2:].any()
    assert_array_equal(info['elapsed_steps'], before['elapsed'] + 1)
