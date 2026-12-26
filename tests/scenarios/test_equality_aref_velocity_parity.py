# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: isolate mj_Jdotv in mj_referenceConstraint by velocity parity.
"""Predict a held-out C frame from the constant, odd and even parts of efc_aref."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields

_XML = """
<mujoco>
  <option integrator="Euler"/>
  <default>
    <geom type="sphere" size=".1" contype="0" conaffinity="0"/>
    <equality solref=".15 1"/>
  </default>
  <worldbody>
    <body name="carrier">
      <joint axis="0 0 1"/>
      <geom/>
      <body name="left" pos="-.4 .1 .2">
        <joint axis="1 0 0"/>
        <geom/>
      </body>
      <body name="right" pos=".3 -.2 .1">
        <joint axis="0 1 0"/>
        <geom/>
      </body>
    </body>
  </worldbody>
  <equality>{rows}</equality>
</mujoco>
"""
_ROWS = {
    "connect": '<connect body1="left" body2="right" anchor=".35 -.21 .32"/>',
    "weld": '<weld body1="left" body2="right" anchor="-.27 .18 -.24" torquescale="1.7"/>',
}


def _frame(model, qpos, qvel, ids):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_referenceConstraint(model, data)
    assert data.nefc == data.ne == len(ids)
    np.testing.assert_array_equal(data.efc_type, mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    np.testing.assert_array_equal(data.efc_id, ids)
    return data


def _check(actual, reference):
    assert_fields({"efc_aref": actual}, {"efc_aref": reference}, "constraint_assemble", dtype=actual.dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kinds", [("connect",), ("weld",), ("connect", "weld")], ids=["connect", "weld", "both"])
@pytest.mark.parametrize(
    "angles,rates",
    [((.3, -.6, .4), (3., -5., 7.)), ((-.7, .8, -.35), (-4., 6., 3.))],
    ids=["opposing", "co-rotating"],
)
def test_equality_aref_velocity_parity(dtype, kinds, angles, rates):
    model = mujoco.MjModel.from_xml_string(_XML.format(rows="".join(_ROWS[kind] for kind in kinds)))
    ids = np.repeat(np.arange(model.neq), [3 if kind == "connect" else 6 for kind in kinds])
    qpos = np.array(angles, dtype=dtype)
    qvel = np.array(rates, dtype=dtype)
    zero, plus, minus, double = [_frame(model, qpos, scale * qvel, ids) for scale in (0, 1, -1, 2)]

    position = zero.efc_aref.astype(dtype)
    forward = plus.efc_aref.astype(dtype)
    reverse = minus.efc_aref.astype(dtype)
    linear = (forward - reverse) / 2
    quadratic = (forward + reverse) / 2 - position
    assert position.dtype == linear.dtype == quadratic.dtype == dtype
    _check(position + 2 * linear + 4 * quadratic, double.efc_aref)

    stiffness, damping, impedance, _ = double.efc_KBIP.astype(dtype).T
    spring = -stiffness * impedance * (double.efc_pos.astype(dtype) - double.efc_margin.astype(dtype))
    base = spring - damping * double.efc_vel.astype(dtype)
    _check(base + 4 * quadratic, double.efc_aref)

    for start in range(0, len(ids), 3):
        block = slice(start, start + 3)
        with pytest.raises(AssertionError, match="efc_aref:"):
            _check(base[block], double.efc_aref[block])
