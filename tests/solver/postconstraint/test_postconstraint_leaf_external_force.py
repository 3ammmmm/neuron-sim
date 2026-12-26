# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: paired leaf-load fixture.
import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan

_TREE = """
<mujoco model="leaf_load">
  <default><geom type="sphere" size=".1" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="root"><joint/><geom/>
      <body name="fork" pos=".5 0 .25"><joint axis="0 1 0"/><geom/>
        <body name="tip" pos=".5 .25 0"><joint/><geom/></body>
        <body name="sibling" pos="0 -.5 .25"><joint/><geom/></body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("load", [(3, -2, 5, 0, 0, 0), (0, 0, 0, -4, 2, 3), (1, 3, -2, 4, -1, 2)],
                         ids=["force", "torque", "combined"])
def test_leaf_external_force(dtype, load):
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    tip, sibling, fork, root = (mjm.body(name).id for name in ("tip", "sibling", "fork", "root"))
    base = mujoco.MjData(mjm)
    base.qpos[:] = (.25, -.5, .75, -.25)
    base.qvel[:] = (-.125, .25, -.375, .5)
    base.xfrc_applied[sibling] = (0, 1, 2, 3, 0, 0)
    mujoco.mj_fwdPosition(mjm, base)
    mujoco.mj_fwdVelocity(mjm, base)
    assert base.ncon == base.nefc == 0
    base.qacc[:] = (.5, -.25, .125, -.375)
    loaded = copy.copy(base)
    loaded.xfrc_applied[tip] = load
    pair = [base, loaded]
    reference = np.stack([out.cfrc_int for out in testing.staged(mjm, pair, "mj_rnePostConstraint")])

    model = loader.put_model(mjm).cast(dtype)

    def batch(field):
        return np.stack([getattr(source, field) for source in pair], dtype=dtype)

    cacc = postconstraint_dof_acc(model, batch("cdof"), batch("cdof_dot"), batch("qvel"), batch("qacc"))
    cacc[:, 0, 3:] = -model.opt.gravity
    for body in range(1, model.nbody):
        cacc[:, body] += cacc[:, model.body_parentid[body]]
    force, torque = np.split(batch("xfrc_applied"), 2, axis=-1)
    arm = batch("xipos") - batch("subtree_com")[:, model.body_rootid]
    cfrc_ext = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    net = postconstraint_body_wrench(batch("cinert"), batch("cvel"), cacc, cfrc_ext)
    actual = postconstraint_force_scan(model, net)

    testing.assert_fields({"cfrc_int": actual}, {"cfrc_int": reference}, "rne_postconstraint", "leaf_load", dtype)
    applied_force, applied_torque = np.split(np.asarray(load), 2)
    for values in (reference, actual):
        delta = values[1] - values[0]
        path = delta[[tip, fork, root, 0]]
        if np.any(applied_force):
            assert np.all(path[:, 3:] @ applied_force < 0)
        else:
            assert np.all(path[:, :3] @ applied_torque < 0)
        np.testing.assert_array_equal(delta[sibling], 0)
