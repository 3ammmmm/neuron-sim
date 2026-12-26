# Copyright 2025 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_util.c (MuJoCo 4.1.0).
# Changes: batched point products.
"""World-point Jdot qvel and an independent rigid-body acceleration check."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.primitives.support import reference as _support

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <default><geom size=".08" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="base" pos=".1 -.2 .3">
      <joint axis="0 0 1"/><joint type="slide" axis="1 0 0"/><geom/>
      <site pos=".2 .1 -.1"/>
      <body name="arm" pos=".4 .1 .2">
        <joint axis="0 1 0"/><joint axis="1 0 1"/><geom/>
        <site pos="-.1 .25 .2"/>
        <body name="tip" pos=".15 -.3 .2">
          <geom pos=".03 .01 -.04"/>
          <site pos=".25 -.12 .17"/><site pos="-.12 .18 -.21"/>
        </body>
      </body>
      <body name="branch" pos="-.3 .2 .1">
        <joint axis="1 1 0"/><geom/><site pos=".2 .3 -.16"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

REST = (0, 0, 0, 0, 0)
MOVING = (1.5, -.75, 1.25, -2, .5)
PARENT = (2, .625, 0, 0, 0)
BRANCH = (0, 0, 0, 0, -1.25)
MIXED = (MOVING, REST, PARENT, BRANCH, (-.5, 1.25, -2, .75, 1), (-3, 1.5, -2.5, 4, -1), REST)


def make_point_inputs(dtype, velocities=MIXED):
    """Return C model/frames and (model, data, world points, body IDs) for replay."""
    mjm = mujoco.MjModel.from_xml_string(XML)
    frames = []
    for env, velocity in enumerate(velocities):
        frame = mujoco.MjData(mjm)
        phase = env % 5
        frame.qpos[:] = np.asarray([.35, -.12, .45 - .15 * phase, -.3, .27 + .2 * phase], dtype=dtype)
        frame.qvel[:] = np.asarray(velocity, dtype=dtype)
        mujoco.mj_forward(mjm, frame)
        frame.qacc[:] = np.asarray([-.75, 1.5, .625, -1, 2], dtype=dtype) * (env + 1)
        frames.append(frame)
    model = put_model(mjm).cast(dtype)
    data = put_data(mjm, frames, model, dtype)
    point = np.stack([frame.site_xpos for frame in frames]).astype(dtype)
    return mjm, frames, model, data, point, mjm.site_bodyid.copy()


def point_jdot_velocity(model, data, point, body_id, qvel):
    """Return linear and angular products, each (nenv, npoint, 3)."""
    jacp_dot, jacr_dot = _support.jac_dot(model, data, point, body_id)
    return (np.einsum('ekvc,ev->ekc', jacp_dot, qvel),
            np.einsum('ekvc,ev->ekc', jacr_dot, qvel))


def c_jdot_velocity(mjm, frames, point, body_id):
    expected = np.empty((*point.shape[:2], 6))
    for env, frame in enumerate(frames):
        for index, body in enumerate(body_id):
            jacp, jacr = np.empty((2, 3, mjm.nv))
            mujoco.mj_jacDot(mjm, frame, jacp, jacr, point[env, index].astype(np.float64), body)
            expected[env, index, :3] = jacr @ frame.qvel
            expected[env, index, 3:] = jacp @ frame.qvel
    return expected


def _point_acceleration(mjm, frames, point, body_id):
    expected = np.empty((*point.shape[:2], 6))
    for env, frame in enumerate(frames):
        mujoco.mj_rnePostConstraint(mjm, frame)
        for index, body in enumerate(body_id):
            acc = expected[env, index]
            mujoco.mj_objectAcceleration(mjm, frame, mujoco.mjtObj.mjOBJ_BODY, body, acc, 0)
            offset = point[env, index] - frame.xipos[body]
            omega = frame.cvel[body, :3]
            acc[3:] += np.cross(acc[:3], offset) + np.cross(omega, np.cross(omega, offset))
    return expected


def _check(actual, expected):
    assert_fields({'cacc': actual}, {'cacc': expected}, 'rne_postconstraint', dtype=actual.dtype)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[(REST,), (MOVING,), (PARENT,), (BRANCH,), MIXED],
                ids=['rest', 'moving', 'parent', 'branch', 'mixed'])
def inputs(request, dtype):
    return make_point_inputs(dtype, request.param)


def test_same_frame_product(inputs, dtype):
    mjm, frames, model, data, point, body_id = inputs
    linear, angular = point_jdot_velocity(model, data, point, body_id, data.qvel)
    assert linear.dtype == angular.dtype == dtype
    expected = c_jdot_velocity(mjm, frames, point, body_id)
    _check(np.concatenate((angular, linear), axis=-1), expected)
    resting = ~data.qvel.any(axis=1)
    assert not linear[resting].any() and not angular[resting].any()


def test_prescribed_acceleration(inputs):
    mjm, frames, model, data, point, body_id = inputs
    linear, angular = point_jdot_velocity(model, data, point, body_id, data.qvel)
    jacp, jacr = _support.jac(model, data, point, body_id)
    linear += np.einsum('ekvc,ev->ekc', jacp, data.qacc)
    angular += np.einsum('ekvc,ev->ekc', jacr, data.qacc)
    _check(np.concatenate((angular, linear), axis=-1), _point_acceleration(mjm, frames, point, body_id))


def test_qacc_independence(dtype):
    mjm, frames, model, data, point, body_id = make_point_inputs(dtype, (MOVING,))
    assert data.qacc.any()
    moving = point_jdot_velocity(model, data, point, body_id, data.qvel)
    zero_acc = data.replace(qacc=np.zeros_like(data.qacc))
    isolated = point_jdot_velocity(model, zero_acc, point, body_id, zero_acc.qvel)
    np.testing.assert_array_equal(moving, isolated)
    frames[0].qacc.fill(0)
    linear, angular = isolated
    _check(np.concatenate((angular, linear), axis=-1), _point_acceleration(mjm, frames, point, body_id))


def test_mixed_witnesses(dtype):
    mjm, frames, model, data, point, body_id = make_point_inputs(dtype)
    tip = body_id == mjm.body('tip').id
    expected = c_jdot_velocity(mjm, frames, point, body_id)[:, tip]
    linear, angular = point_jdot_velocity(model, data, point[:, tip], body_id[tip], data.qvel)
    assert linear[0].any() and angular[0].any()
    assert linear[2].any() and not linear[3].any() and not angular[3].any()
    _check(4 * linear[0], expected[5, :, 3:])
    _check(4 * angular[0], expected[5, :, :3])
    center, _ = point_jdot_velocity(model, data, data.xipos[:, body_id[tip]], body_id[tip], data.qvel)
    with pytest.raises(AssertionError, match='cacc:'):
        _check(center, expected[..., 3:])
    for actual, reference in ((linear[2], expected[2, :, 3:]), (angular[0], expected[0, :, :3])):
        with pytest.raises(AssertionError, match='cacc:'):
            _check(np.zeros_like(actual), reference)
