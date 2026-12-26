# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/support_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Independent MuJoCo support references, using existing field tolerances.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.support import reference as support
from neuron_sim.primitives.support import static as tables
from neuron_sim.runtime import loader
from tests.support import fixtures as testing


@pytest.fixture(params=["pendula", "humanoid"])
def model_name(request):
    return request.param


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture(params=[1, 4])
def nenv(request):
    return request.param


@pytest.fixture(params=["moving", "zero", "limits"])
def case(request, model_name, dtype, nenv):
    mjm = testing.model(model_name)
    sources = testing.states(mjm, nenv, seed=714)
    for env, source in enumerate(sources):
        mujoco.mj_integratePos(mjm, source.qpos, source.qvel, 0.2)
        if request.param == "zero":
            source.qvel[:] = 0
            source.xfrc_applied[:] = 0
        if request.param == "limits":
            for joint in range(mjm.njnt):
                if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (
                    mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
                ):
                    source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, env % 2]
        mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    return mjm, sources, model, data


def _check(actual, expected, segment, field, model_name, dtype):
    testing.assert_fields({field: actual}, {field: expected}, segment, model_name, dtype)


def _points(mjm, nenv, dtype):
    bodies = np.concatenate((np.arange(mjm.nbody), [0, mjm.nbody - 1]))
    points = np.random.default_rng(123).normal(size=(nenv, len(bodies), 3)).astype(dtype)
    return points, bodies


def _jac_reference(mjm, sources, points, bodies, function):
    expected = np.empty((len(sources), len(bodies), 2, mjm.nv, 3))
    for env, source in enumerate(sources):
        for index, body in enumerate(bodies):
            jacp, jacr = np.zeros((3, mjm.nv)), np.zeros((3, mjm.nv))
            function(mjm, source, jacp, jacr, points[env, index].astype(np.float64), int(body))
            expected[env, index] = np.stack((jacp.T, jacr.T))
    return expected[:, :, 0], expected[:, :, 1]


def test_mul_m(case, model_name, dtype):
    mjm, sources, model, data = case
    vec = np.random.default_rng(234).normal(size=(data.nenv, model.nv)).astype(dtype)
    expected = np.empty(vec.shape)
    for env, source in enumerate(sources):
        mujoco.mj_mulM(mjm, source, expected[env], vec[env].astype(np.float64))
    _check(support.mul_m(model, data, vec), expected, "acceleration", "qfrc_smooth", model_name, dtype)
    np.testing.assert_array_equal(support.mul_m(model, data, np.zeros_like(vec)), np.zeros_like(vec))


def test_full_m(case, model_name, dtype):
    mjm, sources, model, data = case
    expected = np.empty((data.nenv, model.nv, model.nv))
    for env, source in enumerate(sources):
        mujoco.mj_fullM(mjm, source, expected[env])
    actual = support.full_m(model, data)
    _check(actual, expected, "crb", "M", model_name, dtype)
    np.testing.assert_array_equal(actual, actual.swapaxes(-1, -2))


def test_jac(case, model_name, dtype):
    mjm, sources, model, data = case
    points, bodies = _points(mjm, data.nenv, dtype)
    expected = _jac_reference(mjm, sources, points, bodies, mujoco.mj_jac)
    for actual, reference in zip(support.jac(model, data, points, bodies), expected, strict=True):
        _check(actual, reference, "transmission", "actuator_moment", model_name, dtype)


def test_jac_dot(case, model_name, dtype):
    mjm, sources, model, data = case
    points, bodies = _points(mjm, data.nenv, dtype)
    expected = _jac_reference(mjm, sources, points, bodies, mujoco.mj_jacDot)
    for actual, reference in zip(support.jac_dot(model, data, points, bodies), expected, strict=True):
        _check(actual, reference, "com_vel", "cdof_dot", model_name, dtype)


def test_apply_ft(case, model_name, dtype):
    mjm, sources, model, data = case
    points, bodies = _points(mjm, data.nenv, dtype)
    rng = np.random.default_rng(456)
    force = rng.normal(size=points.shape).astype(dtype)
    torque = rng.normal(size=points.shape).astype(dtype)
    expected = np.zeros((data.nenv, model.nv))
    for env, source in enumerate(sources):
        for index, body in enumerate(bodies):
            mujoco.mj_applyFT(
                mjm, source, force[env, index].astype(np.float64), torque[env, index].astype(np.float64),
                points[env, index].astype(np.float64), int(body), expected[env]
            )
    actual = support.apply_ft(model, data, force, torque, points, bodies)
    _check(actual, expected, "acceleration", "qfrc_smooth", model_name, dtype)
    expected[:] = 0
    for env, source in enumerate(sources):
        mujoco.mj_applyFT(
            mjm, source, force[env, -1].astype(np.float64), torque[env, -1].astype(np.float64),
            points[env, -1].astype(np.float64), int(bodies[-1]), expected[env]
        )
    actual = support.apply_ft(model, data, force[:, -1], torque[:, -1], points[:, -1], int(bodies[-1]))
    _check(actual, expected, "acceleration", "qfrc_smooth", model_name, dtype)


def test_xfrc_accumulate(case, model_name, dtype):
    mjm, sources, model, data = case
    expected = np.zeros((data.nenv, model.nv))
    for env, source in enumerate(sources):
        for body in range(1, model.nbody):
            mujoco.mj_applyFT(
                mjm, source, source.xfrc_applied[body, :3], source.xfrc_applied[body, 3:],
                source.xipos[body], body, expected[env]
            )
    _check(support.xfrc_accumulate(model, data), expected, "acceleration", "qfrc_smooth", model_name, dtype)


def test_local_to_global(case, model_name, dtype):
    mjm, sources, model, data = case
    rng = np.random.default_rng(567)
    local_pos = rng.normal(size=(model.nbody, 3)).astype(dtype)
    local_quat = rng.normal(size=(model.nbody, 4))
    local_quat = (local_quat / np.linalg.norm(local_quat, axis=-1, keepdims=True)).astype(dtype)
    expected_pos = np.empty((data.nenv, model.nbody, 3))
    expected_mat = np.empty((data.nenv, model.nbody, 3, 3))
    for env, source in enumerate(sources):
        for body in range(model.nbody):
            mujoco.mj_local2Global(
                source, expected_pos[env, body], expected_mat[env, body].reshape(9),
                local_pos[body].astype(np.float64), local_quat[body].astype(np.float64), body, 0
            )
    pos, mat = support.local_to_global(data.xpos, data.xquat, local_pos, local_quat)
    _check(pos, expected_pos, "kinematics", "site_xpos", model_name, dtype)
    _check(mat, expected_mat, "kinematics", "site_xmat", model_name, dtype)


def test_static_tables(case):
    mjm, sources, model, data = case
    mask = tables.body_dof_mask(model)
    assert mask is tables.body_dof_mask(model)
    assert mask.shape == (model.nbody, model.nv) and mask.dtype == np.bool_
    assert not mask.flags.writeable
    points = data.xipos[:1].astype(np.float64)
    jacp, jacr = _jac_reference(mjm, sources[:1], points, np.arange(model.nbody), mujoco.mj_jac)
    np.testing.assert_array_equal(mask, np.any((jacp[0] != 0) | (jacr[0] != 0), axis=-1))
    indices = tables.mass_indices(model)
    assert indices is tables.mass_indices(model)
    for index in indices:
        assert index.dtype == np.int32 and not index.flags.writeable
    rows, cols, diag, lower = indices
    np.testing.assert_array_equal(rows[diag], np.arange(model.nv))
    np.testing.assert_array_equal(cols[diag], np.arange(model.nv))
    assert np.all(rows[lower] > cols[lower])
    assert tables.quaternion_dofs(model) is tables.quaternion_dofs(model)
    assert not tables.quaternion_dofs(model).flags.writeable


@pytest.mark.parametrize("xml", [
    '<mujoco><worldbody><body><geom size=".1"/></body></worldbody></mujoco>',
    '''<mujoco><worldbody>
      <body><freejoint/><geom size=".1"/>
        <body pos=".3 .2 .1"><joint type="ball"/><geom size=".1"/>
          <body pos=".2 -.1 .3"><geom size=".1"/></body>
        </body>
        <body pos="-.3 .2 .1"><joint type="slide"/><joint type="hinge"/><geom size=".1"/></body>
      </body>
      <body pos="1 0 0"><joint type="hinge"/><geom size=".1"/></body>
      <body mocap="true"><geom size=".1"/></body>
    </worldbody></mujoco>''',
], ids=["no_dofs", "free_ball_welded_branches"])
def test_topology_edges(xml, dtype, nenv):
    mjm = mujoco.MjModel.from_xml_string(xml)
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=987), "mj_forward")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    points, bodies = _points(mjm, nenv, dtype)
    for implementation, reference in [(support.jac, mujoco.mj_jac), (support.jac_dot, mujoco.mj_jacDot)]:
        expected = _jac_reference(mjm, sources, points, bodies, reference)
        for actual, want in zip(implementation(model, data, points, bodies), expected, strict=True):
            _check(actual, want, "com_vel", "cdof_dot", "*", dtype)
    expected_mass = np.empty((nenv, model.nv, model.nv))
    expected_force = np.zeros((nenv, model.nv))
    vec = np.ones((nenv, model.nv), dtype=dtype)
    expected_product = np.empty(vec.shape)
    for env, source in enumerate(sources):
        mujoco.mj_fullM(mjm, source, expected_mass[env])
        mujoco.mj_mulM(mjm, source, expected_product[env], vec[env].astype(np.float64))
        for body in range(1, model.nbody):
            mujoco.mj_applyFT(
                mjm, source, source.xfrc_applied[body, :3], source.xfrc_applied[body, 3:],
                source.xipos[body], body, expected_force[env]
            )
    _check(support.full_m(model, data), expected_mass, "crb", "M", "*", dtype)
    _check(support.mul_m(model, data, vec), expected_product, "acceleration", "qfrc_smooth", "*", dtype)
    _check(support.xfrc_accumulate(model, data), expected_force, "acceleration", "qfrc_smooth", "*", dtype)
    empty_points = np.empty((nenv, 0, 3), dtype=dtype)
    empty_bodies = np.empty(0, dtype=np.int32)
    for result in (*support.jac(model, data, empty_points, empty_bodies),
                   *support.jac_dot(model, data, empty_points, empty_bodies)):
        assert result.shape == (nenv, 0, model.nv, 3) and result.dtype == dtype
    np.testing.assert_array_equal(
        support.apply_ft(model, data, empty_points, empty_points, empty_points, empty_bodies),
        np.zeros((nenv, model.nv), dtype=dtype),
    )
