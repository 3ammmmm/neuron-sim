"""imu_specific_force as a query: ideal IMU readings from the body motion of a stepped double pendulum."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim

SCENE = """<mujoco><option timestep="0.005"/><worldbody>
  <body name="upper" pos="0 0 1">
    <joint name="swing" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 0 0 -.5" size=".05"/>
    <site name="imu" pos=".02 .03 -.4" euler="10 20 30"/>
    <body name="lower" pos="0 0 -.5">
      <joint name="bend" type="hinge" axis="1 0 0"/>
      <geom type="box" size=".05 .05 .1" pos="0 0 -.1"/>
      <site name="load" pos=".01 0 -.05" euler="0 30 0"/>
    </body>
  </body>
</worldbody><sensor>
  <accelerometer name="accelerometer" site="imu"/>
  <gyro name="gyro" site="imu"/>
  <force name="force" site="load"/>
  <torque name="torque" site="load"/>
</sensor></mujoco>"""
ACCELEROMETER, GYRO, FORCE, TORQUE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)


def swinging(nenv=3, steps=6, dtype=np.float64, device='reference'):
    """The double pendulum per environment from its own start angles and rates, after a few steps."""
    sim = Sim(SCENE, nenv, device, dtype)
    angles = np.stack((np.linspace(-.8, .6, nenv), np.linspace(.4, -.5, nenv)), axis=1).astype(dtype)
    rates = np.stack((np.linspace(1, -2, nenv), np.linspace(-.5, 3, nenv)), axis=1).astype(dtype)
    sim.reset(qpos=angles, qvel=rates)
    sim.step(steps)
    return sim


def test_imu_specific_force_matches_the_operator_and_the_accelerometer():
    """The query reads the IMU at the accelerometer's site as the operator does from the body motion, and its
    specific force and gyro are the model's accelerometer and gyro readings in the same state."""
    sim = swinging()
    model = sim._model
    imu = 0
    body = np.array([model.site_bodyid[imu]])
    mount_pos, mount_quat = model.site_pos[imu:imu + 1], model.site_quat[imu:imu + 1]
    result = sim.query('imu_specific_force', body_ids=body, mount_pos=mount_pos, mount_quat=mount_quat)

    state = sim.read('xpos', 'xquat', 'xmat', 'subtree_com', 'cvel', 'cacc', 'sensordata')
    nenv, nbody = state['xpos'].shape[:2]
    ids = np.broadcast_to(np.arange(nbody), (nenv, nbody))
    batch = SimpleNamespace(nenv=nenv, dtype=state['xpos'].dtype, **state)
    points = ops.reference('view_material_points')(model, batch, ids, np.zeros((nenv, nbody, 3)))
    gravity = np.broadcast_to(model.opt.gravity, (nenv, 3))
    moving = model.body_dofnum[model.body_weldid] != 0
    angular_vel = np.where(moving[None, :, None], state['cvel'][..., :3], 0)
    expected = ops.reference('imu_specific_force')(state['xquat'], points.acceleration + gravity[:, None], angular_vel,
                                                   state['cacc'][..., :3], body, mount_pos, mount_quat, gravity)
    for actual, wanted in zip(result, expected, strict=True):
        assert_array_equal(actual, wanted)

    limit = 16 * np.finfo(np.float32).eps
    for reading, channels in ((result[1], ACCELEROMETER), (result[2], GYRO)):
        target = state['sensordata'][:, channels]
        assert np.max(np.abs(reading[:, 0] - target) / ((np.abs(target) + 1) * limit)) <= 1


def test_imu_specific_force_needs_the_acceleration_stage():
    sim = Sim('<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>', 1, 'reference')
    sim.step()
    with pytest.raises(ValueError, match='accelerometer'):
        sim.query('imu_specific_force', body_ids=[1], mount_pos=np.zeros((1, 3), np.float32),
                  mount_quat=np.array([[1, 0, 0, 0]], np.float32))


def test_imu_specific_force_reads_nan_only_in_a_blown_up_environment():
    """A non-finite angular velocity in one environment makes that environment's readings NaN; the
    other environments read as the query does on the finite state, and nothing raises."""
    from neuron_sim.sensors.wiring import imu_specific_force as wiring

    sim = swinging()
    model = sim._model
    body = np.array([model.site_bodyid[0]])
    mount = dict(body_ids=body, mount_pos=model.site_pos[:1], mount_quat=model.site_quat[:1])
    state = sim.read('xquat', 'cvel', 'cacc')
    clean = wiring.run(sim, state['xquat'], state['cvel'], state['cacc'], 'reference', **mount)
    cvel = state['cvel'].copy()
    cvel[1, body[0], 0] = np.nan
    blown = wiring.run(sim, state['xquat'], cvel, state['cacc'], 'reference', **mount)
    for actual, wanted in zip(blown, clean, strict=True):
        assert np.isnan(actual[1]).all()
        assert_array_equal(actual[[0, 2]], wanted[[0, 2]])

    inactive = wiring.run(sim, state['xquat'], cvel, state['cacc'], 'reference',
                          active=np.array([[True], [False], [True]]), **mount)
    for actual, wanted in zip(inactive, clean, strict=True):
        assert_array_equal(actual[1], 0)
        assert_array_equal(actual[[0, 2]], wanted[[0, 2]])


def test_imu_specific_force_scales_a_mount_quat_typed_to_four_digits():
    """(0.7071, 0.7071, 0, 0) is 1e-5 off unit length; the query scales it and reads as the exact mount."""
    sim = swinging(dtype=np.float32)
    body, offset = [1], np.zeros((1, 3), np.float32)
    quat = np.array([[.7071, .7071, 0, 0]], np.float32)
    typed = sim.query('imu_specific_force', body_ids=body, mount_pos=offset, mount_quat=quat)
    exact = quat.astype(np.float64)
    exact = (exact / np.linalg.norm(exact, axis=-1, keepdims=True)).astype(np.float32)
    wanted = sim.query('imu_specific_force', body_ids=body, mount_pos=offset, mount_quat=exact)
    for actual, target in zip(typed, wanted, strict=True):
        assert_array_equal(actual, target)


@pytest.mark.parametrize('mount_quat', ([[0, 0, 0, 0]], [[np.nan, 0, 0, 1]]))
def test_imu_specific_force_refuses_a_zero_or_nonfinite_mount_quat(mount_quat):
    from neuron_sim.errors import InvalidArgumentError

    sim = swinging()
    with pytest.raises(InvalidArgumentError, match='mount_quat'):
        sim.query('imu_specific_force', body_ids=[1], mount_pos=np.zeros((1, 3)),
                  mount_quat=np.array(mount_quat, np.float64))
