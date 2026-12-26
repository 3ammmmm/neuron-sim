"""Penetration witnesses for sphere centers inside ellipsoids, checked against MuJoCo C contacts.
"""

from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.narrowphase.sphere_ellipsoid_epa import sphere_ellipsoid_epa
from tests.support.fixtures import assert_fields

CASES = (
    ((.41, .27, .16), (.07, -.03, .055), (0, 0, 0)),
    ((.23, .51, .34), (-.11, .08, .06), (0, 0, 0)),
    ((.31, .18, .46), (.04, .09, -.14), (.42, -.29, .73)),
    ((.28, .49, .19), (.11, -.06, -.03), (-.27, .34, -.52)),
    ((.4, .23, .15), (.08, 0, 0), (0, 0, 0)),
    ((.41, .27, .16), (1.2, .5, .4), (0, 0, 0)),
    ((.4, .23, .15), (.04, .01, 0), (0, 0, 0)),
)


def _reflect(record, center, reflection):
    """Reflect both witnesses and reconstruct the right-handed tangent convention."""
    dist, pos, frame = record
    reflected = frame.reshape(3, 3) * reflection
    tangent = reflection[1 if abs(reflected[0, 1]) < .5 else 2]
    reflected[1] *= tangent
    reflected[2] *= tangent * reflection.prod()
    return dist, center + (pos - center) * reflection, reflected


def _reflect_z(record, center):
    return _reflect(record, center, np.array([1., 1., -1.]))


@pytest.mark.parametrize('fraction', [(0., 0., .5), (.9, 0., 0.)])
def test_internal_axis_float64(fraction):
    axes = np.array([.4, .23, .15])
    _compare(np.float64, [(axes, axes * fraction, (0, 0, 0))], origin=(0., 0., 0.))


def assert_epa_batch(outputs, count, dtype):
    valid, dist, pos, frame = outputs
    assert valid.shape == (count,) and valid.dtype == np.bool_
    assert dist.shape == (count,) and dist.dtype == dtype
    assert pos.shape == (count, 3) and pos.dtype == dtype
    assert frame.shape == (count, 3, 3) and frame.dtype == dtype


def _compare(dtype, cases, iterations=35, origin=(.035, -.06, .025)):
    from tests.support.mujoco_reference import segments

    inputs, references = [], []
    for axes, offset, angles in cases:
        rotation = np.empty(9)
        quat = np.empty(4)
        mujoco.mju_euler2Quat(quat, np.array(angles, dtype=float), 'xyz')
        mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3).astype(dtype)
        center = np.array(origin, dtype=dtype)
        sphere = (center + rotation @ offset).astype(dtype)
        radius = dtype(.087)
        axes = np.array(axes, dtype=dtype)
        model = mujoco.MjModel.from_xml_string(f'''<mujoco><option ccd_iterations="{iterations}"/><worldbody>
          <geom type="ellipsoid" size="{' '.join(map(str, axes.astype(float)))}"/><body><freejoint/>
          <geom type="sphere" size="{float(radius)}"/></body></worldbody></mujoco>''')
        assert segments.gjk_path(model, ('sphere', 'ellipsoid'))
        assert model.geom_type[0] == mujoco.mjtGeom.mjGEOM_ELLIPSOID and np.ptp(axes) > 0
        data = mujoco.MjData(model)
        data.qpos[:3] = sphere
        mujoco.mj_kinematics(model, data)
        data.geom_xpos[0] = center
        data.geom_xmat[0] = rotation.ravel()
        mujoco.mj_collision(model, data)
        np.testing.assert_array_equal(data.geom_xpos, [center, sphere])
        np.testing.assert_array_equal(model.geom_size[0], axes)
        np.testing.assert_array_equal(data.geom_xmat[0], rotation.ravel())
        assert model.geom_size[1, 0] == radius and not model.geom_margin.any()
        inputs.append((sphere, radius, center, rotation, axes))
        inside = np.linalg.norm(rotation.T @ (sphere - center) / axes) < 1
        assert data.ncon == int(inside)
        if data.ncon:
            contact = data.contact[0]
            assert tuple(contact.geom) == (1, 0)
            assert contact.dist < -radius, 'shallow GJK inflation cannot reach this depth at zero margin'
        references.append(data)
    batch = tuple(map(np.stack, zip(*inputs, strict=True)))
    outputs = sphere_ellipsoid_epa(*batch, iterations=iterations)
    assert_epa_batch(outputs, len(references), dtype)
    valid, dist, pos, frame = outputs
    np.testing.assert_array_equal(valid, [data.ncon for data in references])
    if dtype == np.float64:
        got = dict(contact_dist=dist[valid], contact_pos=pos[valid], contact_frame=frame[valid])
        records = [data.contact[0] for data in references if data.ncon]
        want = dict(contact_dist=np.array([item.dist for item in records]),
                    contact_pos=np.stack([item.pos for item in records]),
                    contact_frame=np.stack([item.frame.reshape(3, 3) for item in records]))
        assert_fields(got, want, 'narrowphase_sphere_ellipsoid', dtype=dtype)
        return []

    return [index for index in np.flatnonzero(valid)
            if match_deep(references[index], dist[index], pos[index], frame[index], 'float32').replay]


def match_deep(data, dist, pos, frame, level):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    model = data.model
    ref = mjref.contacts(model, data)
    got = dict(contact_geom=np.array([[[1, 0]]]), contact_includemargin=np.zeros((1, 1), np.float32),
               contact_dist=dist.reshape(1, 1), contact_pos=pos.reshape(1, 1, 3), contact_frame=frame.reshape(1, 1, 9))
    replay = metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, ref)
    table = metrics.Tolerances.load()

    def compare(record):
        return metrics.match_contacts(model, [ref], record, 'narrowphase_sphere_ellipsoid', table,
                                      level, np.float32, replay=[replay])

    match = compare(got)
    if not all(item.ok for item in match.results) and np.array_equal(data.geom_xmat[0], np.eye(3).ravel()):
        origin, sphere = data.geom_xpos.astype(np.float32)
        for signs in product(*[(1, -1) if equal else (1,) for equal in sphere == origin]):
            if -1 not in signs:
                continue
            reflection = np.asarray(signs, dtype=np.float32)
            _, point, reflected = _reflect((dist, pos, frame), origin, reflection)
            candidate = dict(got, contact_pos=point.reshape(1, 1, 3),
                             contact_frame=reflected.reshape(1, 1, 9))
            alternate = compare(candidate)
            if all(item.ok for item in alternate.results):
                return alternate
    assert all(item.ok for item in match.results), [item.line() for item in match.results]
    return match


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cases', [(0,), (1,), (2,), (3,), (4,), (6,), (3, 5, 6, 0, 2, 4, 3)],
                         ids=['triaxial', 'eccentric', 'rotated', 'rotated_negative', 'principal_axis',
                              'symmetry_plane', 'mixed'])
def test_native_penetration(dtype, cases):
    _compare(dtype, [CASES[index] for index in cases])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_iteration_limited_witness(dtype):
    _compare(dtype, [CASES[index] for index in (0, 2, 1)], iterations=12)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotated_interior_batch(dtype, record_property):
    rng = np.random.default_rng(49)
    axes = rng.uniform(.15, .51, (64, 3))
    offsets = rng.uniform(-.5, .5, (64, 3)) * axes
    angles = rng.uniform(-np.pi, np.pi, (64, 3))
    envs = _compare(dtype, zip(axes, offsets, angles, strict=True))
    record_property('replay_envs', str(envs))
