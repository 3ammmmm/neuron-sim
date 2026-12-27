"""Batched inverse kinematics on a NeuronCore: the arm in 128 environments against the host answer."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import DeviceError
from tests.robotics.test_batched_ik import ARM_XML, arm_scene, fk, random_q

pytestmark = pytest.mark.chip

NENV = 128
ITERS = 200
MATCH = 1e-3


def _reached(answer):
    """Environments whose host answer reaches its target.

    The damped least-squares loop from the zero pose stops in a local minimum for some reachable targets (with
    seed 40, 10 of the 128 environments: a joint pinned at its limit or a stationary point; an independent
    float64 loop on MuJoCo Jacobians stops at the same errors, and more iterations do not help). Those
    environments still have to match the host answer; only the reached ones can be checked against the target.
    """
    reached = answer.error < MATCH
    assert reached.mean() > 0.5
    return reached


@pytest.fixture(scope="module")
def targets():
    pos, quat = fk(ARM_XML, random_q(NENV, seed=40))
    return pos, quat


@pytest.fixture(scope="module")
def cpu_answer(targets):
    pos, quat = targets
    _, arm, _ = arm_scene(nenv=NENV, device="cpu")
    return arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=ITERS)


def test_trainium_matches_cpu_and_leaves_the_state(targets, cpu_answer):
    pos, quat = targets
    _, arm, sim = arm_scene(nenv=NENV, device="trainium")
    before = sim.read("qpos", "qvel")
    result = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=ITERS)
    after = sim.read("qpos", "qvel")
    np.testing.assert_array_equal(after["qpos"], before["qpos"])
    np.testing.assert_array_equal(after["qvel"], before["qvel"])

    assert result.qpos.shape == (NENV, arm.n_qpos)
    np.testing.assert_allclose(result.qpos, cpu_answer.qpos, atol=MATCH)
    np.testing.assert_allclose(result.error, cpu_answer.error, atol=MATCH)
    reached = _reached(cpu_answer)
    assert np.all(result.error[reached] < MATCH)
    np.testing.assert_allclose(fk(ARM_XML, result.qpos[reached])[0], pos[reached], atol=MATCH)


def test_trainium_two_links_on_a_subset(targets):
    ids = np.arange(0, NENV, 3)
    pos, quat = fk(ARM_XML, random_q(ids.size, seed=41), ("link4", "hand"))
    quat[:, 0] = np.nan                          # link4: position only
    _, cpu_arm, _ = arm_scene(nenv=NENV, device="cpu")
    expected = cpu_arm.inverse_kinematics(["link4", "hand"], pos=pos, quat=quat, env_ids=ids, iters=ITERS)
    _, arm, sim = arm_scene(nenv=NENV, device="trainium")
    before = sim.read("qpos")["qpos"]
    result = arm.inverse_kinematics(["link4", "hand"], pos=pos, quat=quat, env_ids=ids, iters=ITERS)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)
    np.testing.assert_allclose(result.qpos, expected.qpos, atol=MATCH)
    reached = _reached(expected)
    np.testing.assert_allclose(fk(ARM_XML, result.qpos[reached], ("link4", "hand"))[0], pos[reached], atol=MATCH)


def test_trainium_apply_writes_the_answer(targets, cpu_answer):
    pos, quat = targets
    _, arm, sim = arm_scene(nenv=NENV, device="trainium")
    result = arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=ITERS, apply=True)
    np.testing.assert_allclose(arm.get_qpos(), result.qpos, atol=1e-6)
    np.testing.assert_array_equal(arm.get_qvel(), 0.0)
    np.testing.assert_allclose(arm.get_links_pos("hand"), fk(ARM_XML, result.qpos)[0], atol=MATCH)
    reached = _reached(cpu_answer)
    np.testing.assert_allclose(arm.get_links_pos("hand")[reached], pos[reached], atol=MATCH)


def test_trainium_recomputes_derived_fields_from_the_restored_state(targets):
    # The state comes back exactly; the derived fields are those of a forward pass on it, not of the last step.
    pos, quat = targets
    _, arm, sim = arm_scene(nenv=NENV, device="trainium")
    arm.set_qvel(np.full(arm.n_dofs, 0.5, dtype=np.float32))
    sim.step(5)
    before = sim.read("qpos", "qvel")
    arm.inverse_kinematics("hand", pos=pos, quat=quat, iters=5)
    after = sim.read("qpos", "qvel", "xpos")
    np.testing.assert_array_equal(after["qpos"], before["qpos"])
    np.testing.assert_array_equal(after["qvel"], before["qvel"])
    sim.forward()
    np.testing.assert_array_equal(sim.read("xpos")["xpos"], after["xpos"])


def test_trainium_refuses_several_environments_per_partition(targets):
    pos, _ = targets
    with ns.envs_per_partition(2):
        _, arm, sim = arm_scene(nenv=2 * NENV, device="trainium")
    before = sim.read("qpos")["qpos"]
    with pytest.raises(DeviceError, match="envs_per_partition"):
        arm.inverse_kinematics("hand", pos=pos[0, 0])
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], before)
