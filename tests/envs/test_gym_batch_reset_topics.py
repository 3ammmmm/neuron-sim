"""GymBatch and SceneStep resets restore attached-topic state as Sim.reset does, on every device."""

import numpy as np
import pytest

from neuron_sim import randomize, sensors
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_step_extension import SceneStep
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
    gym = GymBatch(MODEL, NENV, device, options=_options())
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    before = _records(gym.sim)
    _same(before, _records(reference_sim))

    gym.reset([1, 3])
    reference_sim.reset([1, 3])

    after = _records(gym.sim)
    _same(after, _records(reference_sim))
    redrawn = [name for name in after if not np.array_equal(after[name][[1, 3]], before[name][[1, 3]])]
    assert redrawn, "the reset rows keep the randomize record of the previous episode"
    for name in after:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]], err_msg=name)
    np.testing.assert_array_equal(gym.sim.reset_counts(), [1, 2, 1, 2])
    np.testing.assert_array_equal(gym.sim.reset_counts(), reference_sim.reset_counts())


@pytest.mark.parametrize("device", DEVICES)
def test_autoreset_redraws_and_counts_like_sim_reset(device):
    gym = GymBatch(MODEL, NENV, device, options=_options(), max_episode_steps=1, autoreset=True)
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    action = np.zeros((NENV, 1), np.float32)

    gym.reset()
    reference_sim.reset()
    _, _, _, truncated, info = gym.step(action)
    reference_sim.write(ctrl=action)
    reference_sim.step()
    reference_sim.reset()

    assert truncated.all() and info["autoreset"].all()
    _same(_records(gym.sim), _records(reference_sim))
    np.testing.assert_array_equal(gym.sim.reset_counts(), np.full(NENV, 3))
    np.testing.assert_array_equal(gym.sim.reset_counts(), reference_sim.reset_counts())
    state = gym.sim.read("qpos", "qvel")
    np.testing.assert_array_equal(state["qpos"], np.zeros((NENV, 1), np.float32))
    np.testing.assert_array_equal(state["qvel"], np.zeros((NENV, 1), np.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_scene_step_reset_keeps_the_redraw_and_the_counts(device):
    scene = Scene(MODEL, NENV, device=device)
    scene.sim.attach(*_options(), sensors.Options(views=True))
    api = SceneStep(scene)
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    before = _records(scene.sim)

    api.reset([0, 2])
    reference_sim.reset([0, 2])

    after = _records(scene.sim)
    _same(after, _records(reference_sim))
    assert any(not np.array_equal(after[name][[0, 2]], before[name][[0, 2]]) for name in after)
    for name in after:
        np.testing.assert_array_equal(after[name][[1, 3]], before[name][[1, 3]], err_msg=name)
    np.testing.assert_array_equal(scene.sim.reset_counts(), [2, 1, 2, 1])
    np.testing.assert_array_equal(scene.sim.reset_counts(), reference_sim.reset_counts())


def test_scene_step_asks_for_the_views_next_to_other_topics():
    scene = Scene(MODEL, NENV, device="cpu")
    scene.sim.attach(*_options())
    with pytest.raises(OptionsError, match="views=True"):
        SceneStep(scene)


def test_scene_step_failed_publication_puts_the_whole_host_batch_back(monkeypatch):
    scene = Scene(MODEL, NENV, device="cpu")
    scene.sim.attach(*_options(), sensors.Options(views=True))
    api = SceneStep(scene)
    scene.sim.step()
    records = _records(scene.sim)
    state = scene.sim.read("qpos", "qvel")
    published = {name: getattr(scene.sim._data, name).copy() for name in ("view_header", "view_values")}

    def fail(*args, **kwargs):
        raise RuntimeError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(views, "publish", fail)
        with pytest.raises(RuntimeError, match="publication failed"):
            api.reset([1])

    _same(_records(scene.sim), records)
    _same(scene.sim.read("qpos", "qvel"), state)
    _same({name: getattr(scene.sim._data, name) for name in published}, published)
    np.testing.assert_array_equal(scene.sim.reset_counts(), np.ones(NENV))
