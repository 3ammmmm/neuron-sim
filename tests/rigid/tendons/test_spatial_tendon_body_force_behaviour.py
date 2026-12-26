# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched path replay test.
"""Compare rerouted tendon loads and whole-tree forces with mj_rnePostConstraint."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import BINDING
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice

_XML = """
<mujoco>
  <default><geom contype="0" conaffinity="0" mass="1" size=".125"/></default>
  <worldbody>
    <body name="base" pos="-1.5 0 -.5">
      <joint type="slide" axis="0 0 1"/><geom/><site name="lower"/>
      <body name="tip" pos="0 0 .5">
        <joint type="slide" axis="1 0 0"/><geom/><site name="start"/>
      </body>
    </body>
    <body><joint name="offset" type="slide" axis="0 1 0"/>
      <geom name="guide" type="{shape}" size=".5 1"/><site name="side" pos="0 1 0"/>
    </body>
    <site name="end" pos="1.5 0 0"/><site name="upper" pos="-1.5 0 1"/>
  </worldbody>
  <tendon>
    <spatial name="cable"><site site="start"/><geom geom="guide" sidesite="side"/><site site="end"/></spatial>
    <spatial name="lift"><site site="lower"/><site site="upper"/></spatial>
  </tendon>
  <actuator><motor tendon="cable"/><motor tendon="lift"/></actuator>
</mujoco>
"""
_PATH = ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")
_FORCES = ("cfrc_ext", "cfrc_int")


def _solve(mjm, offset, env):
    state = mujoco.MjData(mjm)
    state.joint("offset").qpos[:] = offset
    state.ctrl[:] = (-2048 - 256 * env, -32 - env)
    mujoco.mj_forward(mjm, state)
    assert state.ncon == state.nefc == 0
    assert np.all(state.actuator_force != 0)
    return state


def _check_path(data, states, dtype):
    path = tuple(getattr(data, name) for name in _PATH)
    for name, field in zip(_PATH, path, strict=True):
        assert field.shape == (len(states), *getattr(states[0], name).shape)
        assert field.dtype == (dtype if name == "wrap_xpos" else np.int32)
    for env, state in enumerate(states):
        np.testing.assert_array_equal(data.ten_wrapadr[env], state.ten_wrapadr)
        np.testing.assert_array_equal(data.ten_wrapnum[env], state.ten_wrapnum)
        for tendon, start in enumerate(state.ten_wrapadr):
            active = slice(start, start + state.ten_wrapnum[tendon])
            obj, xpos = tendon_path_slice(*path, env, tendon)
            testing.assert_fields(
                {"wrap_obj": obj, "wrap_xpos": xpos},
                {"wrap_obj": state.wrap_obj.ravel()[active], "wrap_xpos": state.wrap_xpos.reshape(-1, 3)[active]},
                "tendon", dtype=dtype,
            )


def _forces(model, data):
    tendon = spatial_tendon_body_force(model, data.ten_wrapadr, data.ten_wrapnum, data.wrap_obj,
                                       data.wrap_xpos, data.actuator_force, data.subtree_com)
    zero = np.zeros_like(tendon)
    return postconstraint_force_handoff(model, data, contact=zero, equality=zero, tendon=tendon, user=zero)


def _frame(mjm, model, previous, offsets, dtype):
    states = [_solve(mjm, offset, env) for env, offset in enumerate(offsets)]
    inputs = (*BINDING.reads, "cinert", "cvel", "cdof_dot", "qvel", "qacc", "actuator_force")
    solved = loader.put_data(mjm, states, model, dtype)
    data = previous.replace(**{name: getattr(solved, name) for name in inputs})
    current = launcher.run_segment(model, data, "tendon", device="reference")
    _check_path(current, states, dtype)
    cacc = post_cacc_from_motion(model, current.cdof, current.cdof_dot, current.qvel, current.qacc)
    result = _forces(model, current.replace(cacc=cacc))
    answers = testing.staged(mjm, states, "mj_rnePostConstraint")
    fields = ("cacc", *_FORCES)
    expected = {name: np.stack([getattr(answer, name) for answer in answers]) for name in fields}
    testing.assert_fields({name: getattr(result, name) for name in fields}, expected, "rne_postconstraint", dtype=dtype)
    return result, expected


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape", ["sphere", "cylinder"])
@pytest.mark.parametrize("offsets,changed", [((-.125,), 0), ((-1., -.125, -.25), 1)])
def test_reroute(dtype, shape, offsets, changed):
    mjm = mujoco.MjModel.from_xml_string(_XML.format(shape=shape))
    model = loader.put_model(mjm).cast(dtype)
    old, _ = _frame(mjm, model, loader.make_data(model, len(offsets), dtype), offsets, dtype)
    direct = list(offsets)
    direct[changed] = -1.
    new, expected = _frame(mjm, model, old, direct, dtype)
    for frame, count in ((old, 4), (new, 2)):
        np.testing.assert_array_equal(frame.ten_wrapnum[changed], [count, 2])
        np.testing.assert_array_equal(frame.ten_wrapadr[changed], [0, count])

    obj, xpos = new.wrap_obj.copy(), new.wrap_xpos.copy()
    end = new.ten_wrapnum[changed].sum()
    obj[changed].reshape(-1)[end:] = mjm.geom("guide").id
    xpos[changed].reshape(-1, 3)[end:] = [7, -11, 13]
    poisoned = _forces(model, new.replace(wrap_obj=obj, wrap_xpos=xpos))
    stale = _forces(model, new.replace(**{name: getattr(old, name) for name in _PATH}))
    neighbors = np.arange(len(offsets)) != changed
    for field, body in zip(_FORCES, ("tip", "base"), strict=True):
        actual = getattr(new, field)
        np.testing.assert_array_equal(getattr(poisoned, field), actual)
        np.testing.assert_array_equal(getattr(stale, field)[neighbors], actual[neighbors])
        witness = (changed, mjm.body(body).id, 4)
        assert np.sign(getattr(old, field)[witness]) == np.sign(getattr(stale, field)[witness]) != 0
        assert actual[witness] == expected[field][witness] == 0
        with pytest.raises(AssertionError, match=f"{field}:"):
            testing.assert_fields({field: getattr(stale, field)[witness]}, {field: expected[field][witness]},
                                  "rne_postconstraint", dtype=dtype)
