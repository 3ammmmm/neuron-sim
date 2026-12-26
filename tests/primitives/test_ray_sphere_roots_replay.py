"""Freeze world-space sphere rays and replay their unnormalized parameters."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.primitives.ray_prim.reference import ray_sphere
from neuron_sim.types import GeomType, Model, Option
from tests.primitives.test_ray_mesh import run
from tests.primitives.test_ray_prim import check


def freeze(path, count):
    pos = np.array([1.73, -.84, 2.36])
    index = np.arange(count)
    family = index % 3
    offset = np.array([[-2.4, .31, -.23], [.24, -.37, .13], [-2.4, .31, -.23]])[family]
    offset[:, 0] += .003 * (index // 3)
    vec = np.array([[1.67, -.12, .16], [-.23, 1.43, .39], [-1.67, .12, -.16]])[family]
    np.savez(path, pos=pos, radius=1.17, pnt=pos + offset, vec=vec)


def reference(packet, dtype):
    pos, radius, pnt, vec = (packet[key].astype(dtype) for key in ('pos', 'radius', 'pnt', 'vec'))
    size = np.array([radius, 0., 0.], dtype=dtype)
    local = pnt - pos
    numpy_ref = ray_sphere(size, local, vec)
    center, extent, origins, directions = (field.astype(np.float64) for field in (pos, size, pnt, vec))
    identity = np.eye(3).ravel()
    mujoco_reference = np.array([mujoco.mju_rayGeom(center, identity, extent, origin, direction,
                                                    mujoco.mjtGeom.mjGEOM_SPHERE)
                                 for origin, direction in zip(origins, directions, strict=True)])
    hits = mujoco_reference >= 0
    np.testing.assert_array_equal(numpy_ref >= 0, hits)
    np.testing.assert_array_equal(mujoco_reference[~hits], -1.)
    np.testing.assert_array_equal(numpy_ref[~hits], -1.)
    assert_fields({'ray_dist': numpy_ref}, {'ray_dist': mujoco_reference}, 'ray', 'ray', dtype)
    return size, local, vec, numpy_ref, mujoco_reference


def replay(path, backend, artifacts):
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    if backend not in ('nki', 'compiled'):
        raise ValueError(f'unknown replay backend: {backend}')
    with np.load(path, allow_pickle=False) as packet:
        reference(packet, np.float64)
        size, point, direction, numpy_ref, mujoco_reference = reference(packet, np.float32)

    group = (len(point) + 127) // 128
    rows = np.arange(128 * group).reshape(128, group) % len(point)
    fields = {'geom_type': np.array([GeomType.SPHERE]), 'geom_size': size[None]}
    kernel = _ray_prim.build(Model(Option(), {'ngeom': 1}, fields, {}, np.float32), G=group)
    actual = run(kernel, point[rows, :, None], direction[rows, :, None], backend == 'compiled', artifacts)
    assert actual.shape == (128, group, 1, 1) and actual.dtype == np.float32
    for _name, expected in [('reference', numpy_ref), ('C', mujoco_reference.astype(np.float32))]:
        check(actual, expected[rows, None, None])


@pytest.fixture(scope='module', params=[1, 7, 129])
def frozen(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('sphere') / 'world.npz'
    freeze(path, request.param)
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'pos', 'radius', 'pnt', 'vec'}
        assert packet['pnt'].shape == packet['vec'].shape == (request.param, 3)
    return path


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_replay(frozen, backend, tmp_path):
    replay(frozen, backend, tmp_path)


def test_root_families(frozen):
    with np.load(frozen, allow_pickle=False) as packet:
        for dtype in (np.float64, np.float32):
            size, point, direction, _, mujoco_reference = reference(packet, dtype)
            squared_speed = (direction * direction).sum(axis=1)
            radial = (point * direction).sum(axis=1)
            constant = (point * point).sum(axis=1) - size[0] ** 2
            assert np.all(squared_speed > 1) and np.all(radial**2 - squared_speed * constant > 0)
            family = np.arange(len(point)) % 3
            np.testing.assert_array_equal(constant > 0, family != 1)
            assert np.all(constant != 0) and np.all(radial[family == 2] > 0)
            np.testing.assert_array_equal(mujoco_reference > 0, family != 2)
            slope = radial + mujoco_reference * squared_speed
            assert np.all(slope[family == 0] < 0) and np.all(slope[family == 1] > 0)
