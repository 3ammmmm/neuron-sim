"""GymStep resets and autoresets restore attached-topic state as Sim.reset does, and publish a new generation."""

import numpy as np
import pytest

from neuron_sim import randomize, sensors
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.errors import OptionsError
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim

MODEL = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="cart"><joint name="slide" type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))


def _options():
    return [randomize.Options(mass=(0.5, 1.5), seed=5)]


def _records(sim):
    return sim.solver("randomize").read()


def _same(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
def test_reset_redraws_and_counts_like_sim_reset(device):
    gym = GymStep(MODEL, NENV, device, options=_options())
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    before = _records(gym.sim)
    _same(before, _records(reference_sim))
    published = views.snapshot(gym.sim)
    generation = published.generation.copy()

    _, info = gym.reset([1, 3])
    reference_sim.reset([1, 3])

    after = _records(gym.sim)
    _same(after, _records(reference_sim))
    redrawn = [name for name in after if not np.array_equal(after[name][[1, 3]], before[name][[1, 3]])]
    assert redrawn, "the reset rows keep the randomize record of the previous episode"
    for name in after:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]], err_msg=name)
    np.testing.assert_array_equal(gym.sim.reset_counts(), [1, 2, 1, 2])
    np.testing.assert_array_equal(gym.sim.reset_counts(), reference_sim.reset_counts())
    current = views.snapshot(gym.sim)
    np.testing.assert_array_equal(current.generation, generation + np.array([0, 1, 0, 1]))
    np.testing.assert_array_equal(current.frame[[1, 3]], [0, 0])
    np.testing.assert_array_equal(info["elapsed_steps"], current.frame)


@pytest.mark.parametrize("device", DEVICES)
def test_autoreset_redraws_and_counts_like_sim_reset(device):
    gym = GymStep(MODEL, NENV, device, options=_options(), max_episode_steps=1)
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    action = np.ones((NENV, 1), np.float32)

    gym.reset()
    reference_sim.reset()
    _, _, _, truncated, info = gym.step(action, autoreset=True)
    reference_sim.write(ctrl=action)
    reference_sim.step()
    reference_sim.reset()

    assert truncated.all() and info["_final_observation"].all()
    _same(_records(gym.sim), _records(reference_sim))
    np.testing.assert_array_equal(gym.sim.reset_counts(), np.full(NENV, 3))
    np.testing.assert_array_equal(gym.sim.reset_counts(), reference_sim.reset_counts())
    np.testing.assert_array_equal(info["elapsed_steps"], np.zeros(NENV, np.int64))
    state = gym.sim.read("qpos", "qvel")
    np.testing.assert_array_equal(state["qpos"], np.zeros((NENV, 1), np.float32))
    np.testing.assert_array_equal(state["qvel"], np.zeros((NENV, 1), np.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_duplicate_and_empty_resets_change_nothing(device):
    gym = GymStep(MODEL, NENV, device, options=_options())
    gym.step(np.ones((NENV, 1), np.float32))
    records = _records(gym.sim)
    state = gym.sim.read("qpos", "qvel")

    with pytest.raises(ValueError, match="duplicate"):
        gym.reset([2, 0, 2])
    _, info = gym.reset([])

    _same(_records(gym.sim), records)
    _same(gym.sim.read("qpos", "qvel"), state)
    np.testing.assert_array_equal(gym.sim.reset_counts(), np.ones(NENV))
    np.testing.assert_array_equal(info["elapsed_steps"], np.ones(NENV, np.int64))


def test_failed_publication_puts_the_host_batch_back(monkeypatch):
    gym = GymStep(MODEL, NENV, "cpu", options=_options(), max_episode_steps=2)
    gym.step(np.ones((NENV, 1), np.float32))
    records = _records(gym.sim)
    state = gym.sim.read("qpos", "qvel", "ctrl")
    elapsed = gym._elapsed.copy()

    def fail(*args, **kwargs):
        raise RuntimeError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(views, "publish", fail)
        with pytest.raises(RuntimeError, match="publication failed"):
            gym.reset([1])
        with pytest.raises(RuntimeError, match="publication failed"):
            gym.step(np.full((NENV, 1), 2, np.float32), autoreset=True)

    _same(_records(gym.sim), records)
    _same(gym.sim.read("qpos", "qvel", "ctrl"), state)
    np.testing.assert_array_equal(gym.sim.reset_counts(), np.ones(NENV))
    np.testing.assert_array_equal(gym._elapsed, elapsed)


@pytest.mark.parametrize("device", DEVICES)
def test_views_are_attached_with_the_given_topics(device):
    gym = GymStep(MODEL, NENV, device, options=_options())
    assert gym.sim.solver("sensors").options.views
    given = GymStep(MODEL, NENV, device, options=[*_options(), sensors.Options(views=True)])
    _same(_records(given.sim), _records(gym.sim))


def test_a_sensor_schedule_is_refused():
    with pytest.raises(OptionsError, match="views=True"):
        GymStep(MODEL, NENV, "cpu", options=[*_options(), sensors.Options(schedule=True)])
