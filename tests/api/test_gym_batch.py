"""Public Sim equivalence and per-environment episode boundaries."""

from contextlib import nullcontext

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.runtime import launcher
from tests.support import fixtures as testing
from neuron_sim.sim import Sim

STATE = ("qpos", "qvel", "time", "act")


@pytest.fixture(scope="module")
def pendula():
    model = testing.model("pendula")
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    return model


def _step(device, target, *args):
    from tests.support.kernel_contract_checks import simulator_only
    with simulator_only() if device == "sim" else nullcontext():
        result = target.step(*args)
    trace = launcher.last_run()
    assert (trace["device"], trace["nstep"]) == (device, 1)
    assert trace["steps"][-1]["segment"] == "integrate_euler"
    if device == "sim":
        for entry in trace["steps"]:
            assert entry["device"] == "sim"
            if entry["execution"] == "host":
                assert entry["segment"] in ("qacc <- qacc_smooth", "qfrc_constraint")
            else:
                assert entry["execution"] == entry["executed"] == "simulator"
                assert entry["kernel"] == entry["kernel_module"] == ops.label(entry["segment"], "kernel")
    return result


@pytest.mark.simulator
@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_two_steps_and_last_action(pendula, device, nenv):
    sources = testing.states(pendula, nenv, seed=19)
    initial = {name: np.array([getattr(row, name) for row in sources], np.float32) for name in ("qpos", "qvel")}
    direct = Sim(pendula, nenv, device)
    direct.reset(**initial)
    batches = [GymBatch(pendula, nenv, device, fields=(*STATE, "ctrl"), max_episode_steps=2,
                        observation=lambda state: np.column_stack((state["time"], state["qvel"], state["qpos"])),
                        reward=lambda state: state["qvel"][:, 0] - state["ctrl"][:, 0],
                        terminated=lambda state: state["ctrl"][:, 0] > 0)
               for _ in range(2)]
    for batch in batches:
        assert (batch.nenv, batch.action_width) == (nenv, pendula.nu)
        obs, info = batch.reset(**initial)
        np.testing.assert_array_equal(obs, np.column_stack((np.zeros(nenv), initial["qvel"], initial["qpos"])))
        np.testing.assert_array_equal(info["elapsed_steps"], np.zeros(nenv, np.int64), strict=True)

    for count in (1, 2):
        action = np.array([row.ctrl for row in sources], np.float32) * (-1) ** count
        action[:, 0] = np.where(np.arange(nenv) % 2 == count - 1, 0.5, -0.5)
        direct.write(ctrl=action.copy())
        _step(device, direct)
        expected = direct.read(*STATE)
        changed = action.copy()
        changed[-1, 0] *= -1
        results = []
        for batch, ctrl in zip(batches, (action, changed), strict=True):
            obs, reward, terminated, truncated, info = _step(device, batch, ctrl.copy())
            actual = batch.sim.read(*STATE, "ctrl")
            np.testing.assert_array_equal(actual["ctrl"], ctrl, strict=True)
            np.testing.assert_array_equal(obs, np.column_stack((actual["time"], actual["qvel"], actual["qpos"])),
                                          strict=True)
            np.testing.assert_array_equal(reward, actual["qvel"][:, 0] - ctrl[:, 0], strict=True)
            np.testing.assert_array_equal(terminated, ctrl[:, 0] > 0, strict=True)
            np.testing.assert_array_equal(truncated, np.full(nenv, count == 2), strict=True)
            np.testing.assert_array_equal(info["elapsed_steps"], np.full(nenv, count, np.int64), strict=True)
            results.append(actual)
        normal, variant = results
        testing.assert_fields(normal, expected, "step_smooth", "pendula", np.float32)
        for name in STATE:
            np.testing.assert_array_equal(normal[name], expected[name])
            np.testing.assert_array_equal(variant[name][:-1], normal[name][:-1])
        assert not np.array_equal(variant["qvel"][-1], normal["qvel"][-1])


def test_independent_endings_and_partial_reset(pendula):
    batch = GymBatch(pendula, 4, max_episode_steps=2, terminated=lambda state: state["ctrl"][:, 0] > 0)
    action = np.zeros((4, pendula.nu), np.float32)
    action[::2, 0] = 1
    batch.reset()
    first, _, done, timeout, info = batch.step(action)
    np.testing.assert_array_equal(done, [True, False, True, False])
    assert not timeout.any()
    velocity = np.full((2, pendula.nv), 0.25, np.float32)
    velocity[1] *= -1
    obs, reset_info = batch.reset([3, 2], qvel=velocity)
    np.testing.assert_array_equal(obs[:2], first[:2])
    np.testing.assert_array_equal(obs[[3, 2], pendula.nq:], velocity)
    np.testing.assert_array_equal(reset_info["elapsed_steps"], [1, 1, 0, 0])
    reset_info["elapsed_steps"][:] = 99
    _, reward, done, timeout, second = batch.step(action)
    np.testing.assert_array_equal(info["elapsed_steps"], [1, 1, 1, 1])
    np.testing.assert_array_equal(second["elapsed_steps"], [2, 2, 1, 1])
    np.testing.assert_array_equal(reward, np.zeros(4, np.float32), strict=True)
    np.testing.assert_array_equal(done, [True, False, True, False])
    np.testing.assert_array_equal(timeout, [True, True, False, False])
    _, _, done, timeout, third = batch.step(-action)
    assert not done.any() and timeout.all()
    np.testing.assert_array_equal(third["elapsed_steps"], [3, 3, 2, 2])
    _, info = batch.reset()
    np.testing.assert_array_equal(info["elapsed_steps"], np.zeros(4, np.int64))


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize(("rows", "extra"), [(7, 1), (1, 0), (8, 0)])
def test_action_shape_before_write(pendula, device, rows, extra):
    batch = GymBatch(pendula, 7, device)
    with pytest.raises(ValueError, match="ctrl"):
        batch.step(np.ones((rows, pendula.nu + extra), np.float32))
    for value in batch.sim.read("ctrl", "time").values():
        assert not value.any()


@pytest.mark.parametrize(("name", "value", "error"), [
    ("terminated", True, ValueError), ("terminated", np.ones((7, 1), bool), ValueError),
    ("terminated", np.ones(7), TypeError), ("reward", np.ones(1), ValueError),
    ("observation", np.ones((6, 2)), ValueError),
])
def test_no_callback_broadcast(pendula, name, value, error):
    batch = GymBatch(pendula, 7, **{name: lambda state: value})
    with pytest.raises(error, match=name):
        batch.step(np.zeros((7, pendula.nu), np.float32))


@pytest.mark.parametrize(("limit", "error"), [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_invalid_limit(pendula, limit, error):
    with pytest.raises(error, match="max_episode_steps"):
        GymBatch(pendula, max_episode_steps=limit)
