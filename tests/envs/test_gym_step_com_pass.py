"""GymStep with randomized body mass and centre of mass: the cvel it observes from the batch views is the cvel
of the drawn records, after a step and after a reset that draws new ones."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import randomize
from neuron_sim.envs.gym_step_extension import GymStep, _views_attached
from neuron_sim.io.state import step_batch_views as views

MODEL = """
<mujoco>
  <option timestep="0.01" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      <body name="lower" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder"/><motor joint="elbow"/></actuator>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))
TOLERANCE = dict(rtol=1e-4, atol=1e-5)


def _forward_cvel(sim):
    sim.forward()
    return sim.read("cvel")["cvel"]


@pytest.mark.parametrize("device", DEVICES)
def test_observed_cvel_follows_the_drawn_records_after_step_and_reset(device):
    gym = GymStep(MODEL, NENV, device, options=[randomize.Options(mass=(0.5, 2.0), com=(-0.05, 0.05), seed=7)],
                  fields=("qpos", "qvel", "cvel"), observation=lambda state: state["cvel"])
    assert _views_attached(gym.sim)
    if device != "trainium":
        assert views.declared(gym.sim._model).segment == "step_batch_views_randomize_com_entry"
    gym.reset()
    action = np.ones((NENV, 2), np.float32)
    for _ in range(3):
        obs = gym.step(action)[0]
    assert_allclose(np.asarray(obs), _forward_cvel(gym.sim), **TOLERANCE)

    before = gym.sim.solver("randomize").read()
    qvel = np.array([[1.0, -2.0], [0.5, 1.5]], np.float32)
    obs, _ = gym.reset([1, 2], qvel=qvel)
    after = gym.sim.solver("randomize").read()
    assert any(not np.array_equal(after[name][[1, 2]], before[name][[1, 2]]) for name in after)
    assert_allclose(np.asarray(obs), _forward_cvel(gym.sim), **TOLERANCE)
