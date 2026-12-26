"""Isolated body wrenches, with pre-stage inputs and independent MuJoCo C outputs."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing


def applied_wrench_cases(dtype):
    """Return (model, pre-stage data, loaded body id, C references) in force/torque/zero order."""
    mjm = testing.model("pendula")
    pose = mujoco.MjData(mjm)
    pose.joint("joint5").qpos[:] = 0.5
    pose.joint("joint9").qpos[:] = 0.25
    body = mjm.joint("joint9").bodyid.item()
    sources = [copy.copy(pose) for _ in range(3)]
    sources[0].xfrc_applied[body, :3] = (2, -3, 5)
    sources[1].xfrc_applied[body, 3:] = (-7, 4, 3)
    inputs = testing.staged(mjm, sources, "mj_forward")
    assert mjm.neq == 0 and all(source.ncon == source.nefc == 0 for source in inputs)
    outputs = testing.staged(mjm, inputs, "mj_rnePostConstraint")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    return model, data, body, {"cfrc_ext": np.stack([out.cfrc_ext for out in outputs])}


@pytest.fixture(params=[np.float32, np.float64])
def cases(request):
    return applied_wrench_cases(request.param)


def _compare(actual, reference):
    testing.assert_fields({"cfrc_ext": actual}, {"cfrc_ext": reference},
                          "rne_postconstraint", "pendula", actual.dtype)


@pytest.mark.parametrize("env", [0, 1, 2], ids=["force", "torque", "zero"])
def test_applied_wrench(cases, env):
    model, data, body, reference = cases
    np.testing.assert_array_equal(data.qpos[env], data.qpos[0])
    force, torque = np.split(data.xfrc_applied[env, body], 2)
    assert np.count_nonzero(force) == (3 if env == 0 else 0)
    assert np.count_nonzero(torque) == (3 if env == 1 else 0)
    unloaded = np.arange(model.nbody) != body
    np.testing.assert_array_equal(data.xfrc_applied[env, unloaded], 0)
    np.testing.assert_array_equal(reference["cfrc_ext"][env, unloaded], 0)
    arm = data.xipos[env, body] - data.subtree_com[env, model.body_rootid[body]]
    moment = np.cross(arm, force)
    if env == 0:
        assert np.all(moment != 0)
    actual = np.zeros_like(data.xfrc_applied[env])
    actual[body] = np.concatenate((torque + moment, force))
    _compare(actual, reference["cfrc_ext"][env])


@pytest.mark.parametrize("fault", ["missing_arm", "swapped_halves"])
def test_reject_wrong_wrench(cases, fault):
    _, data, body, reference = cases
    if fault == "missing_arm":
        env = 0
        wrong = np.zeros_like(data.xfrc_applied[env])
        wrong[body, 3:] = data.xfrc_applied[env, body, :3]
    else:
        env = 1
        wrong = data.xfrc_applied[env]
    with pytest.raises(AssertionError, match="cfrc_ext:"):
        _compare(wrong, reference["cfrc_ext"][env])
