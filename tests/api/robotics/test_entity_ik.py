"""Entity.inverse_kinematics on a scene robot: one and two links, all or some environments, apply, errors."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import NotBuiltError
from neuron_sim.robotics.batched_ik import inverse_kinematics
from tests.robotics.test_batched_ik import ARM_XML, arm_scene, fk, random_q

REACHED = 1e-3
FIELDS = ("qpos", "error", "pos_error", "rot_error", "converged", "iterations")


def _rotation_error(reached_quat, target_quat):
    """Angle in radians between orientations ``(..., 4)``."""
    dot = np.abs(np.sum(reached_quat * target_quat, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


def test_one_link_on_every_environment():
    _, arm, sim = arm_scene(nenv=4)
    pos, quat = fk(ARM_XML, random_q(4, seed=20))
    result = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=300)
    assert result.converged.all()
    assert np.all(result.error < REACHED)
    reached_pos, reached_quat = fk(ARM_XML, result.qpos)
    np.testing.assert_allclose(reached_pos, pos, atol=REACHED)
    assert np.all(_rotation_error(reached_quat, quat) < REACHED)


def test_position_only_target():
    _, arm, sim = arm_scene(nenv=3)
    pos, _ = fk(ARM_XML, random_q(3, seed=21))
    result = arm.inverse_kinematics("hand", pos=pos, iters=200)
    assert result.converged.all()
    np.testing.assert_array_equal(result.rot_error, 0.0)
    np.testing.assert_allclose(fk(ARM_XML, result.qpos)[0], pos, atol=REACHED)


def test_two_links():
    _, arm, sim = arm_scene(nenv=4)
    pos, quat = fk(ARM_XML, random_q(4, seed=22), ("link4", "hand"))
    quat[:, 0] = np.nan                         # link4: position only; hand: position and orientation
    result = arm.inverse_kinematics(["link4", "hand"], pos=pos, quat=quat, iters=300)
    assert result.converged.all()
    assert result.pos_error.shape == result.rot_error.shape == (4, 2)
    np.testing.assert_array_equal(result.rot_error[:, 0], 0.0)
    reached_pos, reached_quat = fk(ARM_XML, result.qpos, ("link4", "hand"))
    np.testing.assert_allclose(reached_pos, pos, atol=REACHED)
    assert np.all(_rotation_error(reached_quat[:, 1], quat[:, 1]) < REACHED)


def test_env_ids_subset():
    _, arm, sim = arm_scene(nenv=4)
    before = sim.read("qpos")["qpos"]
    pos, quat = fk(ARM_XML, random_q(2, seed=23))
    result = arm.inverse_kinematics("hand", pos=pos, quat=quat, env_ids=[3, 1], iters=300)
    assert result.qpos.shape == (2, arm.n_qpos)
    assert result.error.shape == (2,)
    assert result.converged.all()
    np.testing.assert_allclose(fk(ARM_XML, result.qpos)[0], pos, atol=REACHED)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)


def test_same_answer_as_the_module_function():
    _, arm, sim = arm_scene(nenv=3)
    pos, quat = fk(ARM_XML, random_q(3, seed=24))
    method = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=50, damping=0.05, max_step=0.3)
    function = inverse_kinematics(arm, "hand", pos=pos, quat=quat, iters=50, damping=0.05, max_step=0.3)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(method, name), getattr(function, name))


def test_result_fields():
    _, arm, sim = arm_scene(nenv=4)
    pos, _ = fk(ARM_XML, random_q(4, seed=25), ("link4", "hand"))
    result = arm.inverse_kinematics(["link4", "hand"], pos=pos, iters=5)
    assert isinstance(result, ns.robotics.IKResult)
    assert result._fields == FIELDS
    assert result.qpos.shape == (4, arm.n_qpos)
    assert result.qpos.dtype == sim.dtype
    assert result.error.shape == (4,)
    assert result.pos_error.shape == (4, 2)
    assert result.rot_error.shape == (4, 2)
    assert result.converged.shape == (4,) and result.converged.dtype == np.bool_
    assert isinstance(result.iterations, int) and 0 <= result.iterations <= 5


def test_apply_false_leaves_the_entity_where_it_was():
    _, arm, sim = arm_scene(nenv=2)
    before = arm.get_qpos().copy()
    pos, quat = fk(ARM_XML, random_q(2, seed=26))
    arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=100)
    np.testing.assert_array_equal(arm.get_qpos(), before)


def test_apply_moves_the_entity():
    _, arm, sim = arm_scene(nenv=2)
    arm.set_qvel(np.full(arm.n_dofs, 0.1, dtype=sim.dtype))
    pos, quat = fk(ARM_XML, random_q(2, seed=27))
    result = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=300, apply=True)
    np.testing.assert_allclose(arm.get_qpos(), result.qpos, atol=1e-6)
    np.testing.assert_array_equal(arm.get_qvel(), 0.0)
    np.testing.assert_allclose(arm.get_links_pos("hand"), pos, atol=REACHED)


def test_apply_on_a_subset_moves_only_those_environments():
    _, arm, sim = arm_scene(nenv=4)
    before = arm.get_qpos().copy()
    pos, _ = fk(ARM_XML, random_q(2, seed=28))
    result = arm.inverse_kinematics("hand", pos=pos, env_ids=[0, 2], iters=200, apply=True)
    after = arm.get_qpos()
    np.testing.assert_allclose(after[[0, 2]], result.qpos, atol=1e-6)
    np.testing.assert_array_equal(after[[1, 3]], before[[1, 3]])
    np.testing.assert_allclose(arm.get_links_pos("hand", env_ids=[0, 2]), pos, atol=REACHED)


def test_unbound_handle_raises_not_built():
    scene = ns.Scene()
    arm = scene.add_robot(ARM_XML, name="arm", fixed_base=True)
    with pytest.raises(NotBuiltError):
        arm.inverse_kinematics("hand", pos=[0.2, 0.0, 0.8])
    scene.build(nenv=1)
    result = arm.inverse_kinematics("hand", pos=[0.2, 0.0, 0.8], iters=0)
    assert result.qpos.shape == (1, arm.n_qpos)


@pytest.mark.simulator
def test_simulator_matches_cpu():
    _, arm, sim = arm_scene(nenv=2)
    pos, quat = fk(ARM_XML, random_q(2, seed=29))
    cpu = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=200, device="cpu")
    kernels = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=200, device="simulator")
    assert cpu.converged.all()
    assert np.all(kernels.error < REACHED)
    np.testing.assert_allclose(kernels.qpos, cpu.qpos, atol=1e-3)
    np.testing.assert_allclose(kernels.error, cpu.error, atol=1e-3)
