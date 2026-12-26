"""Batched inverse kinematics: targets from MuJoCo forward kinematics, limits, subsets, devices, pose_error.

ARM_XML, arm_scene, fk and random_q are shared with other test files; keep their names and behaviour.
"""

import functools

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import ControlError, DeviceError, InvalidArgumentError, InvalidTypeError, ShapeError
from neuron_sim.robotics.batched_ik import IKResult, inverse_kinematics, pose_error
from neuron_sim.sim import Sim

ARM_XML = """<mujoco model="arm">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002"/>
  <default>
    <joint type="hinge" damping="0.5" armature="0.01"/>
    <geom type="capsule" size="0.03" contype="0" conaffinity="0" density="500"/>
  </default>
  <worldbody>
    <body name="link1" pos="0 0 0.1">
      <joint name="joint1" axis="0 0 1" range="-2.8 2.8"/>
      <geom fromto="0 0 0 0 0 0.2"/>
      <body name="link2" pos="0 0 0.2">
        <joint name="joint2" axis="0 1 0" range="-1.7 1.7"/>
        <geom fromto="0 0 0 0 0 0.25"/>
        <body name="link3" pos="0 0 0.25">
          <joint name="joint3" axis="0 0 1" range="-2.8 2.8"/>
          <geom fromto="0 0 0 0.08 0 0.2"/>
          <body name="link4" pos="0.08 0 0.2">
            <joint name="joint4" axis="0 1 0" range="-2.5 2.5"/>
            <geom fromto="0 0 0 -0.08 0 0.2"/>
            <body name="link5" pos="-0.08 0 0.2">
              <joint name="joint5" axis="0 0 1" range="-2.8 2.8"/>
              <geom fromto="0 0 0 0 0 0.2"/>
              <body name="link6" pos="0 0 0.2">
                <joint name="joint6" axis="0 1 0" range="-2.0 2.0"/>
                <geom fromto="0 0 0 0.08 0 0.05"/>
                <body name="link7" pos="0.08 0 0.05">
                  <joint name="joint7" axis="0 0 1" range="-2.8 2.8"/>
                  <geom fromto="0 0 0 0 0 0.08"/>
                  <body name="hand" pos="0 0 0.1">
                    <geom type="box" size="0.02 0.04 0.01"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
"""A 7-hinge serial arm with joint limits on the world body; links link1..link7 and a hand at the tip."""

BALL_XML = """<mujoco model="rig">
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="rig" pos="0 0 1">
      <freejoint name="float"/>
      <geom type="sphere" size="0.05" mass="1"/>
      <body name="upper" pos="0 0 -0.1">
        <joint name="shoulder" type="ball"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="0.5"/>
        <body name="lower" pos="0 0 -0.3">
          <joint name="elbow" type="hinge" axis="0 1 0" range="-2 2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.3" size="0.03" mass="0.5"/>
          <body name="tip" pos="0 0 -0.3">
            <geom type="sphere" size="0.02" mass="0.1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

REACHED = 1e-3


def arm_scene(nenv=4, device="cpu", dtype=np.float32):
    """Build a scene with the arm as entity ``"arm"`` (fixed base); return ``(scene, arm entity, sim)``."""
    scene = ns.Scene()
    arm = scene.add_robot(ARM_XML, name="arm", fixed_base=True)
    sim = scene.build(nenv=nenv, device=device, dtype=dtype)
    return scene, arm, sim


@functools.cache
def _mujoco_model(xml):
    return mujoco.MjModel.from_xml_string(xml)


def fk(xml, qpos, bodies=("hand",)):
    """World positions ``(n, L, 3)`` and quaternions ``(n, L, 4)`` of named bodies, by MuJoCo kinematics.

    ``qpos`` is ``(nq,)`` or ``(n, nq)`` in the model's own order.
    """
    model = _mujoco_model(xml)
    data = mujoco.MjData(model)
    rows = np.atleast_2d(np.asarray(qpos, dtype=np.float64))
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in bodies]
    positions, quaternions = [], []
    for row in rows:
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        positions.append(data.xpos[ids].copy())
        quaternions.append(data.xquat[ids].copy())
    return np.asarray(positions), np.asarray(quaternions)


def _limits():
    model = _mujoco_model(ARM_XML)
    return model.jnt_range[:, 0].copy(), model.jnt_range[:, 1].copy()


def random_q(n, seed, scale=0.4):
    """Seeded joint positions inside a fraction ``scale`` of every joint range."""
    lower, upper = _limits()
    return np.random.default_rng(seed).uniform(scale * lower, scale * upper, size=(n, lower.size))


def _rotate(quat, vector):
    """Rotate ``vector`` by unit quaternions ``(..., 4)`` (w, x, y, z)."""
    w, u = quat[..., :1], quat[..., 1:]
    t = 2.0 * np.cross(u, vector)
    return vector + w * t + np.cross(u, t)


def _axis_quat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis))


# ------------------------------------------------------------------------------------------- convergence


def test_position_target_converges_from_zero_pose():
    _, arm, sim = arm_scene(nenv=4)
    pos, _ = fk(ARM_XML, random_q(4, seed=0))
    result = inverse_kinematics(arm, "hand", pos=pos, iters=200)
    assert result.converged.all()
    assert np.all(result.error < REACHED)
    reached, _ = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached, pos, atol=REACHED)
    np.testing.assert_array_equal(result.rot_error, 0.0)


def test_full_pose_target_converges_from_zero_pose():
    _, arm, sim = arm_scene(nenv=4)
    pos, quat = fk(ARM_XML, random_q(4, seed=1))
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=300)
    assert result.converged.all()
    assert np.all(result.error < REACHED)
    reached_pos, reached_quat = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached_pos, pos, atol=REACHED)
    assert np.all(np.linalg.norm(pose_error(reached_pos, reached_quat, pos, quat)[..., 3:], axis=-1) < REACHED)


def test_two_link_targets_converge():
    _, arm, sim = arm_scene(nenv=4)
    q = random_q(4, seed=2)
    pos, quat = fk(ARM_XML, q, ("link4", "hand"))
    quat[:, 0] = np.nan                        # link4: position only; hand: position and orientation
    result = inverse_kinematics(arm, ["link4", "hand"], pos=pos, quat=quat, iters=300)
    assert result.converged.all()
    assert np.all(result.error < REACHED)
    assert result.pos_error.shape == (4, 2)
    np.testing.assert_array_equal(result.rot_error[:, 0], 0.0)
    reached_pos, reached_quat = fk(ARM_XML, result.qpos, ("link4", "hand"))
    np.testing.assert_allclose(reached_pos, pos, atol=REACHED)
    rotation = pose_error(reached_pos[:, 1], reached_quat[:, 1], target_quat=quat[:, 1])[..., 3:]
    assert np.all(np.linalg.norm(rotation, axis=-1) < REACHED)


def test_local_point_reaches_target():
    _, arm, sim = arm_scene(nenv=2)
    offset = np.array([0.0, 0.03, 0.05])
    hand_pos, hand_quat = fk(ARM_XML, random_q(2, seed=3))
    target = hand_pos + _rotate(hand_quat, offset)
    result = inverse_kinematics(arm, "hand", pos=target, local_pos=offset, iters=200)
    assert result.converged.all()
    reached_pos, reached_quat = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached_pos + _rotate(reached_quat, offset), target, atol=REACHED)


def test_same_target_for_every_environment():
    _, arm, sim = arm_scene(nenv=3)
    pos, _ = fk(ARM_XML, random_q(1, seed=4))
    result = inverse_kinematics(arm, "hand", pos=pos[0, 0], iters=200)
    assert result.converged.all()
    reached, _ = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached[:, 0], np.broadcast_to(pos[0, 0], (3, 3)), atol=REACHED)


def test_one_link_takes_one_target_per_environment():
    _, arm, sim = arm_scene(nenv=3)
    pos, quat = fk(ARM_XML, random_q(3, seed=17))
    flat = inverse_kinematics(arm, "hand", pos=pos[:, 0], quat=quat[:, 0], iters=300)
    nested = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=300)
    assert flat.converged.all()
    np.testing.assert_array_equal(flat.qpos, nested.qpos)
    np.testing.assert_array_equal(flat.error, nested.error)
    by_index = inverse_kinematics(arm, arm._bodies.size - 1, pos=pos[:, 0], iters=5)
    assert by_index.pos_error.shape == (3, 1)
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, ["hand"], pos=pos[:, 0])          # a list of links takes (L, 3) or (n, L, 3)
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, "hand", pos=pos[:2, 0])           # two rows for three environments


def test_float64_simulation():
    _, arm, sim = arm_scene(nenv=2, dtype=np.float64)
    pos, quat = fk(ARM_XML, random_q(2, seed=5))
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=300)
    assert result.qpos.dtype == np.float64
    assert result.converged.all()


# ------------------------------------------------------------------------------------------- limits


def test_limits_respected_for_target_out_of_reach():
    _, arm, sim = arm_scene(nenv=2)
    lower, upper = _limits()
    target = np.array([[[2.0, 0.0, 0.5]], [[0.0, -1.5, 2.5]]])
    result = inverse_kinematics(arm, "hand", pos=target, iters=100)
    assert not result.converged.any()
    assert np.all(result.qpos >= lower - 1e-6)
    assert np.all(result.qpos <= upper + 1e-6)
    assert np.all(result.pos_error > 0.1)


def test_start_outside_limits_is_clamped():
    _, arm, sim = arm_scene(nenv=1)
    lower, upper = _limits()
    start = np.zeros(7)
    start[1] = 3.0                              # joint2 range is (-1.7, 1.7)
    pos, _ = fk(ARM_XML, random_q(1, seed=6))
    result = inverse_kinematics(arm, "hand", pos=pos, init_qpos=start, iters=200)
    assert np.all(result.qpos >= lower - 1e-6)
    assert np.all(result.qpos <= upper + 1e-6)


def test_limits_can_be_ignored():
    _, arm, sim = arm_scene(nenv=1)
    start = np.zeros(7)
    start[1] = 3.0
    result = inverse_kinematics(arm, "hand", pos=[0.0, 0.0, 2.0], init_qpos=start, iters=0, respect_limits=False)
    assert result.qpos[0, 1] == pytest.approx(3.0)


# ------------------------------------------------------------------------------------- environments, start


def test_env_ids_subset():
    _, arm, sim = arm_scene(nenv=4)
    before = sim.read("qpos")["qpos"]
    pos, quat = fk(ARM_XML, random_q(2, seed=7))
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, env_ids=[3, 1], iters=300)
    assert result.qpos.shape == (2, 7)
    assert result.converged.all()
    reached, _ = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached, pos, atol=REACHED)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)


def test_env_ids_apply_writes_only_those_environments():
    _, arm, sim = arm_scene(nenv=4)
    before = sim.read("qpos")["qpos"]
    pos, _ = fk(ARM_XML, random_q(2, seed=8))
    result = inverse_kinematics(arm, "hand", pos=pos, env_ids=[0, 2], iters=200, apply=True)
    after = sim.read("qpos")["qpos"]
    np.testing.assert_allclose(after[[0, 2]][:, arm._qpos_cols], result.qpos, atol=1e-6)
    np.testing.assert_array_equal(after[[1, 3]], before[[1, 3]])


def test_repeated_env_ids_with_different_targets_both_converge():
    """On cpu each result row is solved on its own, so a repeated environment can take two targets."""
    _, arm, sim = arm_scene(nenv=2)
    pos, quat = fk(ARM_XML, random_q(2, seed=11))
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, env_ids=[0, 0], iters=300)
    assert result.converged.all()
    reached, _ = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached, pos, atol=REACHED)


def test_a_diverged_environment_is_left_out_of_the_solve():
    """A NaN starting qpos in one environment does not change the answer of the others."""
    _, arm, sim = arm_scene(nenv=3)
    pos, _ = fk(ARM_XML, random_q(3, seed=12))
    clean = inverse_kinematics(arm, "hand", pos=pos[[0, 2]], env_ids=[0, 2], iters=200)
    qpos = sim.read("qpos")["qpos"].copy()
    qpos[1, arm._qpos_cols[0]] = np.nan
    sim.write(qpos=qpos)
    before = sim.read("qpos")["qpos"]
    result = inverse_kinematics(arm, "hand", pos=pos, iters=200, device="cpu")
    np.testing.assert_allclose(result.qpos[[0, 2]], clean.qpos, atol=1e-5)
    np.testing.assert_allclose(result.error[[0, 2]], clean.error, atol=1e-6)
    assert result.converged.tolist() == [True, False, True]
    assert np.isnan(result.error[1]) and np.isnan(result.pos_error[1]).all()
    np.testing.assert_array_equal(result.qpos[1], before[1, arm._qpos_cols])
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)
    every = inverse_kinematics(arm, "hand", pos=pos[1], env_ids=[1])
    assert not every.converged.any() and every.iterations == 0


def test_empty_env_ids():
    _, arm, sim = arm_scene(nenv=2)
    result = inverse_kinematics(arm, "hand", pos=[0.2, 0.0, 0.8], env_ids=[])
    assert result.qpos.shape == (0, 7)
    assert result.error.shape == (0,)
    assert result.iterations == 0


def test_init_qpos_at_solution_stops_at_once():
    _, arm, sim = arm_scene(nenv=3)
    q = random_q(3, seed=9)
    pos, quat = fk(ARM_XML, q)
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, init_qpos=q)
    assert result.iterations == 0
    assert result.converged.all()
    np.testing.assert_allclose(result.qpos, q, atol=1e-6)


def test_init_qpos_one_row_for_all_environments():
    _, arm, sim = arm_scene(nenv=2)
    q = random_q(2, seed=10)
    pos, _ = fk(ARM_XML, q)
    start = q.mean(axis=0)
    result = inverse_kinematics(arm, "hand", pos=pos, init_qpos=start, iters=200)
    assert result.converged.all()
    zero = inverse_kinematics(arm, "hand", pos=pos, init_qpos=start, iters=0)
    reached, _ = fk(ARM_XML, np.broadcast_to(start, (2, 7)))
    np.testing.assert_allclose(zero.pos_error[:, 0], np.linalg.norm(reached - pos, axis=-1)[:, 0], atol=1e-5)


def test_iters_zero_reports_the_start():
    _, arm, sim = arm_scene(nenv=2)
    pos, _ = fk(ARM_XML, random_q(2, seed=11))
    result = inverse_kinematics(arm, "hand", pos=pos, iters=0)
    assert result.iterations == 0
    np.testing.assert_allclose(result.qpos, 0.0, atol=1e-7)
    start, _ = fk(ARM_XML, np.zeros(7))
    np.testing.assert_allclose(result.pos_error[:, 0], np.linalg.norm(pos - start, axis=-1)[:, 0], atol=1e-5)


def test_selected_dofs_only_move():
    _, arm, sim = arm_scene(nenv=2)
    pos, _ = fk(ARM_XML, random_q(2, seed=12))
    result = inverse_kinematics(arm, "hand", pos=pos, dofs=["joint1", "joint2", "joint4"], iters=50)
    np.testing.assert_array_equal(result.qpos[:, [2, 4, 5, 6]], 0.0)


# ------------------------------------------------------------------------------------------ the simulation


def test_apply_false_leaves_simulation_unchanged():
    _, arm, sim = arm_scene(nenv=2)
    before = sim.read("qpos", "qvel", "xpos")
    pos, quat = fk(ARM_XML, random_q(2, seed=13))
    inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=100)
    after = sim.read("qpos", "qvel", "xpos")
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])


def test_apply_true_writes_and_forwards():
    _, arm, sim = arm_scene(nenv=2)
    arm.set_qvel(np.full(7, 0.1, dtype=np.float32))
    pos, quat = fk(ARM_XML, random_q(2, seed=14))
    result = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=300, apply=True)
    np.testing.assert_allclose(arm.get_qpos(), result.qpos, atol=1e-6)
    np.testing.assert_array_equal(arm.get_qvel(), 0.0)
    np.testing.assert_allclose(arm.get_links_pos("hand"), pos, atol=REACHED)


def test_result_shapes_and_types():
    _, arm, sim = arm_scene(nenv=4)
    pos, _ = fk(ARM_XML, random_q(4, seed=15), ("link4", "hand"))
    result = inverse_kinematics(arm, ["link4", "hand"], pos=pos, iters=5)
    assert isinstance(result, IKResult)
    assert result.qpos.shape == (4, arm.n_qpos)
    assert result.qpos.dtype == sim.dtype
    assert result.error.shape == (4,)
    assert result.pos_error.shape == (4, 2)
    assert result.rot_error.shape == (4, 2)
    assert result.converged.shape == (4,)
    assert result.converged.dtype == np.bool_
    assert isinstance(result.iterations, int)
    assert 0 <= result.iterations <= 5
    np.testing.assert_allclose(result.error, np.max(np.hypot(result.pos_error, result.rot_error), axis=1))


# ---------------------------------------------------------------------------------------------- pose_error


def test_pose_error_is_zero_for_equal_poses():
    pos = np.array([[0.1, 0.2, 0.3], [-1.0, 0.5, 2.0]])
    quat = np.stack([_axis_quat([1, 2, 3], 0.7), _axis_quat([0, 0, 1], -2.0)])
    np.testing.assert_allclose(pose_error(pos, quat, pos, quat), 0.0, atol=1e-12)
    np.testing.assert_allclose(pose_error(pos, quat, pos, -quat), 0.0, atol=1e-12)


def test_pose_error_sign():
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    error = pose_error(np.zeros(3), identity, [1.0, 2.0, 3.0], _axis_quat([0, 0, 1], 0.3))
    np.testing.assert_allclose(error, [1.0, 2.0, 3.0, 0.0, 0.0, 0.3], atol=1e-12)
    error = pose_error(np.zeros(3), identity, target_quat=_axis_quat([0, 0, 1], -0.3))
    np.testing.assert_allclose(error, [0.0, 0.0, 0.0, 0.0, 0.0, -0.3], atol=1e-12)


def test_pose_error_is_world_frame_difference():
    current = _axis_quat([0, 0, 1], 0.2)
    target = _axis_quat([0, 0, 1], 0.5)
    error = pose_error(np.zeros(3), current, target_quat=target)
    np.testing.assert_allclose(error[3:], [0.0, 0.0, 0.3], atol=1e-12)
    current = _axis_quat([1, 0, 0], np.pi / 2)
    target = np.array([1.0, 0.0, 0.0, 0.0])
    error = pose_error(np.zeros(3), current, target_quat=target)
    np.testing.assert_allclose(error[3:], [-np.pi / 2, 0.0, 0.0], atol=1e-12)


def test_pose_error_pi_rotation():
    error = pose_error(np.zeros(3), [1.0, 0.0, 0.0, 0.0], target_quat=[0.0, 1.0, 0.0, 0.0])
    assert np.linalg.norm(error[3:]) == pytest.approx(np.pi)
    np.testing.assert_allclose(np.abs(error[3:]), [np.pi, 0.0, 0.0], atol=1e-12)


def test_pose_error_shortest_rotation():
    error = pose_error(np.zeros(3), [1.0, 0.0, 0.0, 0.0], target_quat=_axis_quat([0, 1, 0], 1.5 * np.pi))
    np.testing.assert_allclose(error[3:], [0.0, -0.5 * np.pi, 0.0], atol=1e-12)


def test_pose_error_missing_parts_are_zero():
    pos = np.zeros((2, 3))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (2, 1))
    target_pos = np.array([[1.0, 0.0, 0.0], [np.nan, np.nan, np.nan]])
    target_quat = np.array([[np.nan] * 4, _axis_quat([1, 0, 0], 0.4)])
    error = pose_error(pos, quat, target_pos, target_quat)
    np.testing.assert_allclose(error, [[1.0, 0, 0, 0, 0, 0], [0, 0, 0, 0.4, 0, 0]], atol=1e-12)
    np.testing.assert_array_equal(pose_error(pos, quat), 0.0)


def test_pose_error_broadcasts_and_normalises():
    pos = np.zeros((5, 2, 3))
    quat = np.tile([2.0, 0.0, 0.0, 0.0], (5, 2, 1))
    error = pose_error(pos, quat, [0.0, 0.0, 1.0], 3.0 * _axis_quat([0, 1, 0], 0.25))
    assert error.shape == (5, 2, 6)
    np.testing.assert_allclose(error[..., 2], 1.0)
    np.testing.assert_allclose(error[..., 4], 0.25, atol=1e-12)


def test_pose_error_rejects_bad_input():
    with pytest.raises(ShapeError):
        pose_error(np.zeros(2), [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ShapeError):
        pose_error(np.zeros((3, 3)), np.tile([1.0, 0, 0, 0], (2, 1)))
    with pytest.raises(InvalidArgumentError):
        pose_error(np.zeros(3), [1.0, 0.0, 0.0, 0.0], target_quat=[0.0, 0.0, 0.0, 0.0])
    with pytest.raises(InvalidArgumentError):
        pose_error(np.zeros(3), [1.0, 0.0, 0.0, 0.0], target_pos=[1.0, np.nan, 0.0])


# ------------------------------------------------------------------------------------------------ errors


def test_ball_and_free_dofs_are_refused():
    sim = Sim(BALL_XML, nenv=1)
    rig = sim.entity("rig")
    with pytest.raises(ControlError):
        inverse_kinematics(rig, "tip", pos=[0.1, 0.0, 0.5], dofs=["shoulder"])
    with pytest.raises(ControlError):
        inverse_kinematics(rig, "tip", pos=[0.1, 0.0, 0.5], dofs=["float"])
    with pytest.raises(ControlError):
        inverse_kinematics(rig, "tip", pos=[0.1, 0.0, 0.5], dofs=["elbow", "shoulder:1"])


def test_default_dofs_skip_ball_and_free_joints():
    sim = Sim(BALL_XML, nenv=1)
    rig = sim.entity("rig")
    before = rig.get_qpos()
    result = inverse_kinematics(rig, "tip", pos=[0.1, 0.0, 0.45], iters=20)
    assert result.qpos.shape == (1, rig.n_qpos)
    elbow = rig.joint("elbow").qpos[0]
    moved = [index for index, column in enumerate(rig._qpos_cols) if column == elbow]
    others = [index for index in range(rig.n_qpos) if index not in moved]
    np.testing.assert_allclose(result.qpos[:, others], before[:, others], atol=1e-7)


def test_no_target_is_refused():
    _, arm, sim = arm_scene(nenv=1)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand")
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=[np.nan, np.nan, np.nan])


def test_bad_targets_are_refused():
    _, arm, sim = arm_scene(nenv=2)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", quat=[0.0, 0.0, 0.0, 0.0])
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=[0.1, np.inf, 0.3])
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, "hand", pos=[0.1, 0.2])
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, ["link4", "hand"], pos=np.zeros((3, 3)))
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, "hand", pos=np.zeros((3, 1, 3)))
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, "hand", pos=[0.1, 0.2, 0.3], local_pos=[0.0, 0.0])
    with pytest.raises(ShapeError):
        inverse_kinematics(arm, "hand", pos=[0.1, 0.2, 0.3], init_qpos=np.zeros(6))
    with pytest.raises(InvalidTypeError, match="rigid Entity"):
        inverse_kinematics("arm", "hand", pos=[0.1, 0.2, 0.3])
    with pytest.raises(InvalidTypeError, match="rigid Entity"):
        inverse_kinematics(sim, "hand", pos=[0.1, 0.2, 0.3])


def test_bad_settings_are_refused():
    _, arm, sim = arm_scene(nenv=1)
    target = [0.2, 0.0, 0.8]
    with pytest.raises(InvalidTypeError):
        inverse_kinematics(arm, "hand", pos=target, iters=1.5)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=target, iters=-1)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=target, damping=-1.0)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=target, step_size=0.0)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=target, max_step=0.0)
    with pytest.raises(InvalidArgumentError):
        inverse_kinematics(arm, "hand", pos=target, rot_weight=np.nan)


def test_device_rules():
    _, arm, sim = arm_scene(nenv=1)
    with pytest.raises(DeviceError):
        inverse_kinematics(arm, "hand", pos=[0.2, 0.0, 0.8], device="trainium")
    with pytest.raises(DeviceError):
        inverse_kinematics(arm, "hand", pos=[0.2, 0.0, 0.8], device="gpu")
    _, arm64, sim64 = arm_scene(nenv=1, dtype=np.float64)
    with pytest.raises(DeviceError):
        inverse_kinematics(arm64, "hand", pos=[0.2, 0.0, 0.8], device="simulator")


def test_trainium_refuses_a_simulation_split_across_cores():
    # Host-only check of the device rule: a stand-in for a trainium Sim built under ns.shards.
    from types import SimpleNamespace

    from neuron_sim.robotics.batched_ik import _device

    data = SimpleNamespace(envs_per_partition=1, shards=(object(), object()))
    split = SimpleNamespace(_device="trn", device="trainium", dtype=np.dtype(np.float32), _data=data)
    with pytest.raises(DeviceError, match="split across 2 cores"):
        _device(split, "trainium")
    with pytest.raises(DeviceError, match="split across 2 cores"):
        _device(split, None)
    assert _device(split, "cpu") == "reference"
    whole = SimpleNamespace(_device="trn", device="trainium", dtype=np.dtype(np.float32),
                            _data=SimpleNamespace(envs_per_partition=1, shards=()))
    assert _device(whole, "trainium") == "trn"


def test_trainium_refuses_a_repeated_environment():
    # Host-only check: on trainium one environment holds one qpos row, so repeats are refused before anything
    # changes; other devices solve each row on its own.
    from neuron_sim.robotics.batched_ik import _once_per_call

    with pytest.raises(InvalidArgumentError, match="repeats an environment"):
        _once_per_call("trn", np.array([0, 0]))
    _once_per_call("trn", np.array([1, 0]))
    _once_per_call("reference", np.array([0, 0]))
    _once_per_call("sim", np.array([0, 0]))


def test_unknown_link_is_refused():
    _, arm, sim = arm_scene(nenv=1)
    with pytest.raises(KeyError):
        inverse_kinematics(arm, "gripper", pos=[0.2, 0.0, 0.8])


# --------------------------------------------------------------------------------------------- simulator


@pytest.mark.simulator
def test_simulator_matches_cpu():
    _, arm, sim = arm_scene(nenv=2)
    pos, quat = fk(ARM_XML, random_q(2, seed=16))
    cpu = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=200, device="cpu")
    kernels = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=200, device="simulator")
    assert cpu.converged.all()
    assert np.all(kernels.error < REACHED)
    np.testing.assert_allclose(kernels.qpos, cpu.qpos, atol=1e-3)
    np.testing.assert_allclose(kernels.error, cpu.error, atol=1e-3)
