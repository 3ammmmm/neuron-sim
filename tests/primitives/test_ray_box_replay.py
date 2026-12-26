"""Replay the primitive ray kernel from a world-space box and rays, without archiving answers."""

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.primitives.ray_prim.reference import ray_box
from neuron_sim.types import GeomType, Model, Option
from tests.primitives.test_ray_mesh import run
from tests.primitives.test_ray_prim import check


def freeze(path, count):
    size = np.array([1.8, .35, .6])
    pos = np.array([.75, -1.25, .4])
    mat = np.array([[.6, -.8, 0.], [.8, .6, 0.], [0., 0., 1.]])
    index = np.arange(count)
    target = np.zeros((count, 3))
    target[:, 0] = np.where(index % 3 == 1, 2.6, 1.4)
    target[:, 1:] = [size[1], .125]
    direction = np.broadcast_to([.05, -1.25, -.025], target.shape)
    travel = np.where(index % 3 == 2, 3.5, 1.) + (index // 3) * .015
    origin = target - travel[:, None] * direction
    np.savez(path, size=size, pos=pos, mat=mat, pnt=pos + origin @ mat.T, vec=direction @ mat.T)


def prepare(packet, dtype):
    fields = tuple(packet[key].astype(dtype) for key in ('size', 'pos', 'mat', 'pnt', 'vec'))
    size, pos, mat, pnt, vec = fields
    point, direction = (pnt - pos) @ mat, vec @ mat
    reference_dist = ray_box(size, point, direction)

    c_size, c_pos, c_mat, c_pnt, c_vec = (field.astype(np.float64) for field in fields)
    geom = mujoco.mjtGeom.mjGEOM_BOX
    c_dist = np.array([mujoco.mju_rayGeom(c_pos, c_mat.ravel(), c_size, origin, ray, geom)
                       for origin, ray in zip(c_pnt, c_vec, strict=True)])
    hits = c_dist >= 0
    np.testing.assert_array_equal(reference_dist >= 0, hits)
    np.testing.assert_array_equal(c_dist[~hits], -1.)
    np.testing.assert_array_equal(reference_dist[~hits], -1.)
    assert_fields({'ray_dist': reference_dist}, {'ray_dist': c_dist}, 'ray', 'ray', dtype)
    return size, point, direction, reference_dist, c_dist


def replay(path, backend, artifacts):
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    with np.load(path, allow_pickle=False) as packet:
        prepare(packet, np.float64)
        size, point, direction, reference_dist, c_dist = prepare(packet, np.float32)

    count = len(point)
    group = (count + 127) // 128
    model = Model(Option(), {'ngeom': 1}, {'geom_size': size[None], 'geom_type': np.array([GeomType.BOX])},
                  {}, np.float32)
    kernel = _ray_prim.build(model, G=group)
    rows = np.arange(128 * group).reshape(128, group) % count
    actual = run(kernel, point[rows, :, None], direction[rows, :, None], backend == 'compiled', artifacts)
    assert actual.shape == (128, group, 1, 1)
    for expected in (reference_dist, c_dist.astype(np.float32)):
        check(actual, expected[rows, None, None])
    return c_dist


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_box_replay(tmp_path, count, backend):
    path = tmp_path / 'world.npz'
    freeze(path, count)
    dist = replay(path, backend, tmp_path)
    hits = np.arange(count) % 3 != 1
    np.testing.assert_array_equal(dist > 0, hits)
    if count >= 3:
        assert dist[2] > dist[0] > 0
