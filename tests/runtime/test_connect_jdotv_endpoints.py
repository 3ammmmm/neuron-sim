# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched connect branch.
"""Reconstruct the connect branch of mj_Jdotv independently of assembly."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.primitives.support import reference as _support


def _model(case):
    bodies = """
      <body pos="-.25 .1 .2">
        <joint axis="0 0 1"/><geom size=".05"/>
        <site name="first" pos=".4 .25 -.1"/>
      </body>"""
    if case == "fixed":
        bodies += '<site name="second" pos=".2 -.1 .3"/>'
    else:
        bodies += """
          <body pos=".3 -.2 .1">
            <joint axis="1 0 0"/><geom size=".05"/>
            <site name="second" pos="-.2 .35 .25"/>
          </body>"""
    if case == "shared":
        bodies = f'<body><joint axis="0 1 0"/><geom size=".05"/>{bodies}</body>'
    return mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option integrator="Euler" jacobian="dense"><flag contact="disable"/></option>
        <worldbody>{bodies}</worldbody>
        <equality><connect site1="first" site2="second" solref=".1 1"/></equality>
      </mujoco>""")


def _frame(mjm, case, env, dtype):
    frame = mujoco.MjData(mjm)
    frame.qpos[:] = np.array([.35, -.45, .2], dtype=dtype)[:mjm.nq] + dtype(.1 * env)
    if case != "zero":
        frame.qvel[:] = np.array([2.5, -1.75, 3.25], dtype=dtype)[:mjm.nv] + dtype(.25 * env)
    mujoco.mj_fwdPosition(mjm, frame)
    mujoco.mj_comVel(mjm, frame)
    mujoco.mj_referenceConstraint(mjm, frame)
    assert frame.ne == frame.nefc == 3
    assert np.all(frame.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    assert np.all(frame.efc_id == 0)
    return frame


@pytest.mark.parametrize("case", ["fixed", "moving", "shared", "zero"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 4])
def test_connect_jdotv_endpoints(case, dtype, nenv):
    mjm = _model(case)
    frames = [_frame(mjm, case, env, dtype) for env in range(nenv)]
    model = put_model(mjm)
    data = put_data(mjm, frames, model, dtype)
    sites = [mjm.eq_obj1id[0], mjm.eq_obj2id[0]]
    bodies = mjm.site_bodyid[sites]
    points = data.site_xpos[:, sites]
    jacp, _ = _support.jac(model, data, points, bodies)
    jacdot, _ = _support.jac_dot(model, data, points, bodies)
    velocity = np.einsum("evc,ev->ec", jacp[:, 0] - jacp[:, 1], data.qvel)
    endpoints = np.einsum("ekvc,ev->ekc", jacdot, data.qvel)
    first, second = endpoints[:, 0], endpoints[:, 1]
    correction = -(first - second)

    kbip = np.stack([frame.efc_KBIP for frame in frames])
    stiffness, damping, impedance, _ = np.moveaxis(kbip, -1, 0)
    reference = np.stack([frame.efc_aref for frame in frames])
    ref_vel = np.stack([frame.efc_vel for frame in frames])
    ref_pos = np.stack([frame.efc_pos - frame.efc_margin for frame in frames])
    ref_correction = reference - (-damping * ref_vel - stiffness * impedance * ref_pos)
    base = -damping.astype(dtype) * velocity - stiffness.astype(dtype) * impedance.astype(dtype) * (
        points[:, 0] - points[:, 1]
    )

    def check_correction(value):
        testing.assert_fields({"efc_aref": value}, {"efc_aref": ref_correction},
                              "constraint_assemble", dtype=dtype)

    check_correction(correction)
    testing.assert_fields(
        {"efc_vel": velocity, "efc_aref": base + correction},
        {"efc_vel": ref_vel, "efc_aref": reference},
        "constraint_assemble", dtype=dtype,
    )
    if case == "zero":
        np.testing.assert_array_equal(endpoints, 0)
    elif case == "fixed":
        np.testing.assert_array_equal(second, 0)
        assert np.any(first)
    else:
        for wrong in (second, -first, -correction):
            with pytest.raises(AssertionError, match="efc_aref:"):
                check_correction(wrong)
