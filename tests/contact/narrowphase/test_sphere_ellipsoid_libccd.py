"""Sphere against ellipsoid contacts with native CCD disabled, checked against MuJoCo C contacts.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.sphere_ellipsoid_libccd import sphere_ellipsoid_libccd
from tests.support.fixtures import assert_fields


@pytest.mark.parametrize('seed', [None, 903, 904, 905], ids=['rotated', '903', '904', '905'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotated_contact(seed, dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option ccd_iterations="35" ccd_tolerance="1e-6"><flag nativeccd="disable" multiccd="enable"/></option>
      <worldbody><geom name="ball" type="sphere" size="0.000375"/>
        <body><freejoint/><geom name="egg" type="ellipsoid" size="0.0015 0.00096 0.0006000000000000001"/></body>
      </worldbody><contact><pair geom1="ball" geom2="egg"/></contact></mujoco>''')
    data = mujoco.MjData(model)
    center = (0.00023897850839863486, -0.0004652721007727755, -6.5325918656096e-05)
    angles = (-1.4008271222298503, 2.495235343171055, 1.0346599818284599)
    if seed is not None:
        rng = np.random.default_rng(seed)
        center = rng.uniform(-0.0004, 0.0004, 3)
        angles = rng.uniform(-np.pi, np.pi, 3)
    data.qpos[:3] = center
    mujoco.mju_euler2Quat(data.qpos[3:], np.asarray(angles), 'xyz')
    mujoco.mj_kinematics(model, data)
    size = model.geom_size.astype(dtype)
    pos = data.geom_xpos.astype(dtype)
    mat = data.geom_xmat.reshape(2, 3, 3).astype(dtype)
    tolerance = dtype(model.opt.ccd_tolerance)
    model.geom_size[:], model.opt.ccd_tolerance = size, tolerance
    data.geom_xpos[:], data.geom_xmat[:] = pos, mat.reshape(2, 9)
    mujoco.mj_collision(model, data)

    valid, dist, midpoint, frame = sphere_ellipsoid_libccd(
        pos[0], mat[0], size[0], pos[1], mat[1], size[1],
        ccd_iterations=model.opt.ccd_iterations, ccd_tolerance=tolerance)
    assert valid == data.ncon == 1
    contact = data.contact[0]
    assert_fields(dict(contact_dist=dist, contact_pos=midpoint, contact_frame=frame),
                  dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3)),
                  'narrowphase_sphere_ellipsoid@mpr', dtype=dtype)


def _scene():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option><flag nativeccd="disable" multiccd="enable"/></option>
      <worldbody><geom name="sphere" type="sphere" size="0.125"/>
      <body><freejoint/><geom name="ellipsoid" type="ellipsoid" size="0.5 0.32 0.2"/></body>
      </worldbody><contact><pair geom1="sphere" geom2="ellipsoid"/></contact>
      </mujoco>''')


CASES = {
    'separated': ((0.71, 0, 0), (0, 0, 0), 0),
    'touch': ((0.625, 0, 0), (0, 0, 0), 0),
    'coincident': ((0, 0, 0), (0, 0, 0), 1),
    'major': ((0.57, 0, 0), (0, 0, 0), 1),
    'minor': ((0, 0, -0.29), (0, 0, 0), 1),
    'oblique': ((0.38, -0.19, 0.13), (0, 0, 0), 1),
    'rotated': ((0.36, 0.18, 0.09), (0.1, -0.24, 0.49), 1),
    'margin': ((0.64, 0, 0), (0, 0, 0), 1, 0.023),
    'oblique_margin': ((0.31517809, 0.36887590, 0.11334831), (0, 0, 0), 1, 0.023),
}


def _compare(cases, dtype, iterations=None, tolerance=None):
    model = _scene()
    if tolerance is not None:
        model.opt.ccd_tolerance = tolerance
    if iterations is not None:
        model.opt.ccd_iterations = iterations
    size = model.geom_size.astype(dtype)
    model.geom_size[:] = size
    inputs, expected = [], []
    for offset, angles, count, *pair_margin in cases:
        data = mujoco.MjData(model)
        data.qpos[:3] = offset
        mujoco.mju_euler2Quat(data.qpos[3:], np.array(angles, dtype=float), 'xyz')
        mujoco.mj_kinematics(model, data)
        pos = data.geom_xpos.astype(dtype)
        mat = data.geom_xmat.reshape(2, 3, 3).astype(dtype)
        margin = dtype(pair_margin[0] if pair_margin else 0)
        inputs.append((pos, mat, margin))
        data.geom_xpos[:] = pos
        data.geom_xmat[:] = mat.reshape(2, 9)
        model.pair_margin[:] = margin
        mujoco.mj_collision(model, data)
        assert data.ncon == count
        if margin > 0:
            assert 0 < data.contact.dist[0] < margin
        expected.append((data.ncon, data.contact.dist.copy(), data.contact.pos.copy(),
                         data.contact.frame.copy().reshape(-1, 3, 3)))

    centers, mats, margins = map(np.stack, zip(*inputs, strict=True))
    valid, dist, pos, frame = sphere_ellipsoid_libccd(
        centers[:, 0], mats[:, 0], size[0], centers[:, 1], mats[:, 1], size[1], margin=margins,
        ccd_iterations=model.opt.ccd_iterations, ccd_tolerance=model.opt.ccd_tolerance)
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, [row[0] for row in expected])
    for index, (name, field) in enumerate(zip(('contact_dist', 'contact_pos', 'contact_frame'),
                                              (dist, pos, frame), strict=True), 1):
        want = np.concatenate([row[index] for row in expected])
        assert_fields({name: field[valid]}, {name: want}, 'narrowphase_sphere_ellipsoid', dtype=dtype)
        if dtype == np.float64:
            np.testing.assert_array_equal(field[valid].view(np.uint64), want.view(np.uint64))
        np.testing.assert_array_equal(field[~valid], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', CASES)
def test_single_pair(case, dtype):
    _compare([CASES[case]], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_poses(dtype):
    _compare(CASES.values(), dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_limited_refinement(dtype):
    _compare([CASES['oblique'], CASES['rotated']], dtype, iterations=3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_refinement_with_rotated_ellipsoids(dtype):
    rng = np.random.default_rng(103)
    _compare([(rng.uniform(-0.15, 0.15, 3), rng.uniform(-2, 2, 3), 1, 0) for _ in range(129)], dtype)


def test_tight_portal_midpoint():
    rng = np.random.default_rng(103)
    cases = [(rng.uniform(-0.15, 0.15, 3), rng.uniform(-2, 2, 3), 1) for _ in range(129)]
    _compare(cases, np.float64, iterations=100, tolerance=1e-13)
