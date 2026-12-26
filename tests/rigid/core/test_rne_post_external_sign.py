# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: paired wrench sign test.
"""Check the external subtraction in mj_rnePostConstraint at fixed acceleration."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.runtime.test_postconstraint_applied_wrench import applied_wrench_cases


def _replay(model, data):
    cacc = postconstraint_dof_acc(model, data.cdof, data.cdof_dot, data.qvel, data.qacc)
    cacc[:, 0, 3:] = -model.opt.gravity
    for body in range(1, model.nbody):
        cacc[:, body] += cacc[:, model.body_parentid[body]]

    force, torque = np.split(data.xfrc_applied[:, 1:], 2, axis=-1)
    arm = data.xipos[:, 1:] - data.subtree_com[:, model.body_rootid[1:]]
    cfrc_ext = np.zeros_like(data.xfrc_applied)
    cfrc_ext[:, 1:] = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    net = postconstraint_body_wrench(data.cinert, data.cvel, cacc, cfrc_ext)
    return {"cfrc_ext": cfrc_ext, "cfrc_int": postconstraint_force_scan(model, net)}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("env", [0, 1], ids=["force", "torque"])
def test_external_subtraction(dtype, env):
    model, cases, leaf, _ = applied_wrench_cases(dtype)
    assert leaf not in model.body_parentid
    mjm = testing.model("pendula")
    base = mujoco.MjData(mjm)
    base.qpos[:] = cases.qpos[env]
    base.joint("joint9").qvel[:] = .5
    mujoco.mj_fwdPosition(mjm, base)
    mujoco.mj_fwdVelocity(mjm, base)
    assert base.ncon == base.nefc == 0
    base.joint("joint9").qacc[:] = -.25
    loaded = copy.copy(base)
    loaded.xfrc_applied[leaf] = cases.xfrc_applied[env, leaf]
    pair = [base, loaded]

    actual = _replay(model, loader.put_data(mjm, pair, model, dtype))
    outputs = testing.staged(mjm, pair, "mj_rnePostConstraint")
    want = {name: np.stack([getattr(out, name) for out in outputs]) for name in ("cfrc_ext", "cfrc_int")}
    testing.assert_fields(actual, want, "rne_postconstraint", "pendula", dtype)

    external = (want["cfrc_ext"][1] - want["cfrc_ext"][0])[leaf]
    assert np.any(external[:3]) and np.any(external[3:]) == (env == 0)
    expected_delta = np.zeros_like(want["cfrc_int"][0])
    body = leaf
    while body != 0:
        expected_delta[body] = -external
        body = model.body_parentid[body]
    expected_delta[0] = -external
    delta = actual["cfrc_int"][1] - actual["cfrc_int"][0]
    testing.assert_fields({"cfrc_int": delta}, {"cfrc_int": expected_delta}, "rne_postconstraint", "pendula", dtype)
