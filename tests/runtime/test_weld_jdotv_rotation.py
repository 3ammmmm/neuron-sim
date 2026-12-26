# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched weld Jdot*v.
"""Isolate the two three-row corrections in mj_Jdotv, outside assembly."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.primitives.vector_math.reference import quat_inv, quat_mul, quat_mul_axis
from neuron_sim.primitives.support.reference import jac_dot


def _model(kind, scale):
    endpoints = (
        'body1="left" body2="right" anchor=".2 -.3 .1" relpose=".3 .2 -.1 .5 .5 -.5 .5"'
        if kind == "body" else 'site1="first" site2="second"'
    )
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option integrator="Euler" jacobian="dense"/>
      <default><geom size=".1" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body>
          <joint axis="0 0 1"/><geom/>
          <body name="left" pos=".4 -.1 .2">
            <joint axis="0 1 0"/><geom/>
            <site name="first" pos=".3 .2 -.1" quat=".5 .5 -.5 .5"/>
          </body>
        </body>
        <body name="right" pos="-.2 .3 .1">
          <joint axis="1 0 0"/><geom/>
          <site name="second" pos=".2 -.3 .1" quat=".5 -.5 .5 .5"/>
        </body>
      </worldbody>
      <equality><weld {endpoints} torquescale="{scale}" solref=".2 1"/></equality>
    </mujoco>""")


def _frame(mjm, dtype, env, moving):
    frame = mujoco.MjData(mjm)
    frame.qpos[:] = np.array([.4 + .2 * env, -.6, .7 - .3 * env], dtype=dtype)
    if moving:
        frame.qvel[:] = np.array([2.4, -1.7 + env, 3.1 - .5 * env], dtype=dtype)
    mujoco.mj_forward(mjm, frame)
    assert frame.nefc == frame.ne == 6
    np.testing.assert_array_equal(frame.efc_type, mujoco.mjtConstraint.mjCNSTR_EQUALITY.value)
    np.testing.assert_array_equal(frame.efc_id, 0)
    return frame


def _deriv(quat, omega):
    return 0.5 * quat_mul(np.concatenate((np.zeros_like(omega[:, :1]), omega), axis=1), quat)


def _weld_jdotv(model, data):
    eq = model.eq_data[0]
    objects = np.array([model.eq_obj1id[0], model.eq_obj2id[0]])
    if model.eq_objtype[0] == mujoco.mjtObj.mjOBJ_SITE:
        bodies = model.site_bodyid[objects]
        points = data.site_xpos[:, objects]
        quats = quat_mul(data.xquat[:, bodies], model.site_quat[objects])
    else:
        bodies = objects
        anchors = eq[:6].reshape(2, 3)[::-1]
        points = data.xpos[:, bodies] + np.einsum('ebij,bj->ebi', data.xmat[:, bodies], anchors)
        quats = data.xquat[:, bodies].copy()
        quats[:, 0] = quat_mul(quats[:, 0], eq[6:10])

    jacp, jacr = jac_dot(model, data, points, bodies)
    translation = np.einsum('evc,ev->ec', jacp[:, 0] - jacp[:, 1], data.qvel)
    angular = np.einsum('evc,ev->ec', jacr[:, 0] - jacr[:, 1], data.qvel)
    omega0, omega1 = data.cvel[:, bodies, :3].swapaxes(0, 1)
    domega = omega0 - omega1
    q0r, quat1 = quats.swapaxes(0, 1)
    inverse = quat_inv(quat1)
    left = quat_mul(quat_mul_axis(quat_inv(_deriv(quat1, omega1)), domega), q0r)
    middle = quat_mul(quat_mul_axis(inverse, angular), q0r)
    right = quat_mul(quat_mul_axis(inverse, domega), _deriv(q0r, omega0))
    rotation = 0.5 * (left + middle + right)[:, 1:] * eq[10]
    return translation, rotation


def _check(actual, reference, dtype):
    testing.assert_fields({'efc_aref': actual}, {'efc_aref': reference}, 'constraint_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['body', 'site'])
@pytest.mark.parametrize('scale', [0., .25, 2.5])
@pytest.mark.parametrize('moving', [False, True], ids=['zero', 'moving'])
def test_weld_jdotv_rotation(dtype, kind, scale, moving):
    mjm = _model(kind, scale)
    frames = [_frame(mjm, dtype, env, moving) for env in range(3 if moving else 1)]
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, frames, model, dtype)
    translation, rotation = _weld_jdotv(model, data)

    aref = np.stack([frame.efc_aref for frame in frames])
    base = []
    for frame in frames:
        stiffness, damping, impedance, _ = frame.efc_KBIP.T
        base.append(-damping * frame.efc_vel - stiffness * impedance * (frame.efc_pos - frame.efc_margin))
    base = np.stack(base)
    correction = base - aref
    _check(translation, correction[:, :3], dtype)
    _check(rotation, correction[:, 3:], dtype)
    _check(base.astype(dtype) - np.concatenate((translation, rotation), axis=1), aref, dtype)

    if not moving:
        np.testing.assert_array_equal(correction, 0)
        np.testing.assert_array_equal(translation, 0)
        np.testing.assert_array_equal(rotation, 0)
    elif not scale:
        np.testing.assert_array_equal(rotation, 0)
        assert np.any(correction[:, :3])
    else:
        frame = frames[0]
        assert np.any(frame.efc_pos[3:])
        assert np.any(np.cross(frame.body('left').cvel[:3], frame.body('right').cvel[:3]))
        for wrong in (np.zeros_like(rotation), translation, rotation / scale):
            with pytest.raises(AssertionError, match='efc_aref:'):
                _check(wrong[:1], correction[:1, 3:], dtype)
