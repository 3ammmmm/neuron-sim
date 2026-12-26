"""Localize applied-wrench deltas at fixed postconstraint stage inputs."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan

_TREE = """
<mujoco>
  <option gravity="0 0 -8"/>
  <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="left" pos="-2 0 1"><joint/><geom/>
      <body name="left_tip" pos="1 .5 0"><joint/><geom pos="0 0 .5"/></body>
    </body>
    <body name="right" pos="2 1 0"><joint/><geom/>
      <body name="right_tip" pos="0 1 .5"><joint/><geom pos=".5 0 0"/></body>
    </body>
  </worldbody>
</mujoco>
"""
_LOAD = (2, -3, 5, -1, 4, 3)


@pytest.fixture(params=[np.float32, np.float64])
def cases(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string(_TREE)
    base = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, base)
    assert base.ncon == base.nefc == mjm.ntendon == 0
    tips = [mjm.body(name).id for name in ("left_tip", "right_tip")]
    roots = [mjm.body(name).id for name in ("left", "right")]
    assert np.any(np.cross(base.subtree_com[roots[1]] - base.subtree_com[roots[0]], _LOAD[:3]))
    assert np.all(np.any(np.cross(base.xipos[tips] - base.subtree_com[roots], _LOAD[:3]), axis=-1))
    inputs = [copy.copy(base) for _ in range(3)]
    for source, tip in zip(inputs[1:], tips, strict=True):
        source.xfrc_applied[tip] = _LOAD

    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, inputs, model, dtype)
    np.testing.assert_array_equal(model.body_rootid[tips], roots)
    np.testing.assert_array_equal(model.body_parentid, mjm.body_parentid)
    for name in ("xipos", "subtree_com", "xfrc_applied"):
        expected = np.stack([getattr(source, name) for source in inputs], dtype=dtype)
        np.testing.assert_array_equal(getattr(data, name), expected, strict=True, err_msg=name)
    for env, tip in enumerate([None, *tips]):
        expected = np.zeros_like(data.xfrc_applied[env])
        if tip is not None:
            expected[tip] = _LOAD
        np.testing.assert_array_equal(data.xfrc_applied[env], expected, err_msg="input load placement")

    outputs = testing.staged(mjm, inputs, "mj_rnePostConstraint")
    np.testing.assert_array_equal(outputs[0].cfrc_ext, 0)
    reference = {}
    for name in ("cfrc_ext", "cfrc_int"):
        values = np.stack([getattr(out, name) for out in outputs])
        reference[name] = values - values[:1]
    return model, data, reference


@pytest.mark.parametrize("env", [0, 1, 2], ids=["unloaded", "first-tree", "second-tree"])
def test_two_root_wrench_delta(cases, env):
    model, data, reference = cases
    force, torque = np.split(data.xfrc_applied, 2, axis=-1)
    arm = data.xipos - data.subtree_com[:, model.body_rootid]
    external = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    np.testing.assert_array_equal(external[0], 0, err_msg="unloaded cfrc_ext")
    delta = external - external[:1]

    def compare(name, actual):
        got, want = actual[env, 1:], reference[name][env, 1:]
        testing.assert_fields({name: got}, {name: want},
                              "rne_postconstraint", "two_roots", data.xipos.dtype)
        np.testing.assert_array_equal(got, want, err_msg=name)

    compare("cfrc_ext", delta)
    compare("cfrc_int", postconstraint_force_scan(model, -delta))
