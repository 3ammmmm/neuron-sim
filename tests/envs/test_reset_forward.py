"""The env wrappers run the rows they reset forward, so observations after a reset show the new state's derived
fields (``xpos``, sensor readings, actuator forces); the rows that were not reset keep their stored bytes.

The expected rows come from a plain Sim reset the same way and run forward as a whole batch.
"""

import numpy as np
import pytest

from neuron_sim.envs.backend_step_extension import BackendStep
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_step_extension import SceneStep
from neuron_sim.sim import Sim

XML = """
<mujoco>
  <option timestep="0.01" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      <body name="lower" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
        <site name="tip" pos="0.4 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator><position joint="shoulder" kp="10"/><motor joint="elbow"/></actuator>
  <sensor><framepos objtype="site" objname="tip"/><jointvel joint="elbow"/></sensor>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))
TOLERANCE = dict(rtol=1e-5, atol=1e-6)
DERIVED = ("xpos", "sensordata", "actuator_force", "qfrc_actuator")
FIELDS = ("qpos", "qvel", *DERIVED)
ROWS = [3, 1]
QPOS = np.array([[0.5, -0.25], [-1.0, 0.75]], np.float32)
QVEL = np.array([[1.0, 2.0], [-0.5, 0.0]], np.float32)


def _observe(state):
    return np.concatenate([state[name].reshape(NENV, -1) for name in FIELDS], axis=1)


def _action():
    return (np.arange(NENV * 2).reshape(NENV, 2) - 3).astype(np.float32) / 4


def _expected(device, ids=ROWS, **overrides):
    """The fields of a plain Sim whose rows ``ids`` were reset with ``overrides``, after a whole-batch forward."""
    sim = Sim(XML, NENV, device)
    sim.reset(ids, **overrides)
    sim.forward()
    return sim.read(*FIELDS)


def _matches(actual, expected, rows):
    for name in DERIVED:
        np.testing.assert_allclose(actual[name][rows], expected[name][rows], err_msg=name, **TOLERANCE)
    for name in ("qpos", "qvel"):
        np.testing.assert_array_equal(actual[name][rows], expected[name][rows], err_msg=name)


@pytest.mark.parametrize("device", DEVICES)
def test_gym_batch_reset_rows_run_forward(device):
    gym = GymBatch(XML, NENV, device, fields=FIELDS, observation=_observe)
    for _ in range(3):
        gym.step(_action())
    others = [0, 2]
    before = gym.sim.read(*gym.sim.fields())
    obs, _ = gym.reset(ROWS, qpos=QPOS, qvel=QVEL)
    after = gym.sim.read(*gym.sim.fields())
    for name, value in before.items():
        assert after[name][others].tobytes() == value[others].tobytes(), name
    _matches(after, _expected(device, qpos=QPOS, qvel=QVEL), ROWS)
    np.testing.assert_array_equal(obs, _observe(gym.sim.read(*FIELDS)), strict=True)
    # The forward of a reset is not a step of the user's: last_run still describes the last step.
    assert gym.sim.last_run()["nstep"] == 1


@pytest.mark.parametrize("device", DEVICES)
def test_gym_batch_autoreset_rows_run_forward(device):
    gym = GymBatch(XML, NENV, device, fields=FIELDS, observation=_observe, max_episode_steps=2, autoreset=True)
    gym.step(_action())
    obs, _, _, truncated, info = gym.step(_action())
    assert truncated.all() and info["autoreset"].all()
    every = list(range(NENV))
    _matches(gym.sim.read(*FIELDS), _expected(device, ids=every), every)
    np.testing.assert_array_equal(obs, _observe(gym.sim.read(*FIELDS)), strict=True)
    assert not np.array_equal(obs, info["final_observation"])
    assert gym.sim.last_run()["nstep"] == 1


@pytest.mark.parametrize("device", DEVICES)
def test_gym_step_reset_rows_run_forward(device):
    gym = GymStep(XML, NENV, device, fields=FIELDS, observation=_observe)
    for _ in range(2):
        gym.step(_action())
    obs, _ = gym.reset(ROWS, qpos=QPOS, qvel=QVEL)
    live = gym.sim.read(*FIELDS)
    _matches(live, _expected(device, qpos=QPOS, qvel=QVEL), ROWS)
    # qpos, qvel and xpos come from the published frame, the other fields from the live batch.
    np.testing.assert_allclose(obs[ROWS], _observe(live)[ROWS], **TOLERANCE)


@pytest.mark.parametrize("device", DEVICES)
def test_scene_step_reset_rows_run_forward(device):
    api = SceneStep(Scene(XML, NENV, device))
    api.sim.write(ctrl=_action())
    api.sim.step(2)
    api.reset(ROWS)
    _matches(api.sim.read(*FIELDS), _expected(device), ROWS)


@pytest.mark.parametrize("device", DEVICES)
def test_backend_step_reset_rows_run_forward(device):
    api = BackendStep(JointBackend(XML, NENV, device))
    api.control(2, pending=_action())
    api.reset(ROWS, qpos=QPOS, qvel=QVEL)
    _matches(api.sim.read(*FIELDS), _expected(device, qpos=QPOS, qvel=QVEL), ROWS)


def test_empty_reset_runs_no_forward():
    gym = GymBatch(XML, NENV, fields=FIELDS, observation=_observe)
    gym.step(_action())
    before, record = gym.sim.read(*gym.sim.fields()), gym.sim.last_run()
    gym.reset([])
    after = gym.sim.read(*gym.sim.fields())
    for name, value in before.items():
        assert after[name].tobytes() == value.tobytes(), name
    assert gym.sim.last_run() == record
