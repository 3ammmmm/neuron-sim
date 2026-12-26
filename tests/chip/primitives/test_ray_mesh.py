"""Replay the triangle mesh rays on Trainium and resolve the returned parameter against individual C faces."""


import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.primitives.ray_mesh.reference import ray_mesh
from tests.primitives import test_ray_triangle_mesh_replay as replay

pytestmark = pytest.mark.chip


def _chip(vertices, pnt, vec):
    from neuron_sim.runtime import device as _device

    group = (len(pnt) + 127) // 128
    rows = (np.arange(128 * group) % len(pnt)).reshape(128, group, 1)
    kernel = replay.probe(vertices, group)
    # Partition p holds rays p * G .. p * G + G - 1, staged as 128 * G environment rows.
    packed = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    for name, array in zip(kernel.reads, (pnt, vec), strict=True):
        packed.fields[name] = ((1, 3), array.dtype)
        staged = np.ascontiguousarray(array[rows].reshape(128 * group, 1, 3))
        packed.tensors[name] = [_device._upload_batch(staged, name, None)]
    for name in kernel.writes:
        packed.fields[name] = ((1, 1), np.dtype(np.float32))
        packed.tensors[name] = [None]
    launches = []
    _device._launch(replay.model(vertices), packed, kernel, launches)
    assert len(launches) == 1 and launches[0]['executed'] == 'chip'
    hit, dist = (_device.read_field(packed, name).ravel()[:len(pnt)] for name in kernel.writes)
    return hit, dist, launches[0]


def _reference(mesh, pnt, vec):
    def cast(faces):
        return np.array([mujoco.mju_raySkin(len(faces), len(mesh.mesh_vert), faces, mesh.mesh_vert,
                                            origin, direction, None)
                         for origin, direction in zip(pnt, vec, strict=True)])

    nearest = cast(mesh.mesh_face)
    faces = np.stack([cast(face[None]) for face in mesh.mesh_face], axis=1)
    faces[faces < 0] = np.inf
    np.testing.assert_array_equal(np.where(nearest < 0, np.inf, nearest), faces.min(axis=1))
    return nearest, faces


def _check(hit, dist, reference, faces):
    valid = reference >= 0
    np.testing.assert_array_equal(hit, valid, err_msg='hit mismatch')
    actual, expected = dist[valid], reference[valid]
    assert np.all(actual >= 0)
    testing.assert_fields({'ray_dist': actual}, {'ray_dist': expected}, 'ray', 'ray', dist.dtype)
    candidates = faces[valid]
    delta = abs(candidates - expected[:, None])
    band = 16 * np.finfo(np.float32).eps * abs(expected) if dist.dtype == np.float32 else np.zeros_like(expected)
    legal = delta <= band[:, None]
    source = abs(candidates - actual[:, None]).argmin(axis=1)
    assert legal[np.arange(len(source)), source].all(), 'not a nearest face'
    return source, int((legal.sum(axis=1) > 1).sum())


def _run(case, vertices, pnt, vec):
    vertices, pnt, vec = (np.ascontiguousarray(array, np.float32) for array in (vertices, pnt, vec))
    mesh = replay.model(vertices)
    origins, directions = pnt.astype(np.float64), vec.astype(np.float64)
    reference, faces = _reference(mesh, origins, directions)
    numpy_ref = ray_mesh(mesh, 0, origins, directions)
    assert numpy_ref.dtype == np.float64 and np.all(np.isposinf(numpy_ref[reference < 0]))
    _check(np.isfinite(numpy_ref), numpy_ref, reference, faces)
    hit, dist, launch = _chip(vertices, pnt, vec)
    source, ties = _check(hit, dist, reference, faces)
    counts = np.bincount(source, minlength=len(vertices)).tolist()
    return counts, ties


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp('mesh') / 'replay.npz'
    replay.freeze(path, 2, 129)
    with np.load(path, allow_pickle=False) as data:
        return data['vertices'], data['pnt'], data['vec']


def test_replay(packet):
    counts, _ = _run('replay', *packet)
    assert counts == [43, 43]


def _layers(packet):
    vertices, _, _ = packet
    return np.stack((vertices[0], vertices.mean(axis=0), vertices[1]))


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_face_order(packet, order):
    _, pnt, vec = packet
    origins = pnt.copy()
    origins[1::3] = [.21, .31, 1.]
    counts, _ = _run(f'order-{order}', _layers(packet)[list(order)], origins, vec)
    assert counts == [43, 43, 43]


@pytest.mark.parametrize('side', ['front', 'back', 'miss'])
def test_sides(packet, side):
    _, pnt, vec = packet
    rows = slice(2 if side == 'back' else 0, None, 3)
    origins = pnt[rows].copy()
    if side == 'miss':
        origins[:, :2] = [.92, .87]
    counts, _ = _run(side, _layers(packet), origins, vec[rows])
    assert counts == {'front': [0, 0, 43], 'back': [43, 0, 0], 'miss': [0, 0, 0]}[side]


def test_tied_front(packet):
    vertices, pnt, vec = packet
    tied = vertices[[0, 1, 1]]
    tied[2, :, 2] = np.nextafter(tied[2, :, 2], np.float32(np.inf))
    counts, ties = _run('tie', tied, pnt, vec)
    assert ties == 43 and counts[0] == 43 and sum(counts[1:]) == 43


def test_offsets_and_angles(packet):
    offsets, angles = np.meshgrid(np.linspace(-.32, .78, 25), np.linspace(-.21, .21, 21))
    slope = np.tan(angles.ravel())
    origins = np.column_stack((offsets.ravel() - 1.7 * slope, np.full(slope.size, .27), np.full(slope.size, 3.)))
    directions = np.column_stack((slope, np.zeros_like(slope), -np.ones_like(slope)))
    counts, _ = _run('offset-angle', _layers(packet), origins, directions)
    assert min(counts) > 0 and sum(counts) < slope.size


@pytest.mark.parametrize('index', range(6))
def test_rigid_mesh(packet, index):
    rng = np.random.default_rng([1273, index])
    quat = rng.standard_normal(4)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
    transform = rotation.reshape(3, 3).T
    shift = rng.uniform(-1, 1, 3)
    _, pnt, vec = packet
    counts, _ = _run(f'rigid-{index}', _layers(packet) @ transform + shift, pnt @ transform + shift, vec @ transform)
    assert counts == [43, 0, 43]


def test_reject_farthest_and_false_hit(packet):
    vertices, pnt, vec = packet
    nearest, faces = _reference(replay.model(vertices), pnt.astype(np.float64), vec.astype(np.float64))
    hit = nearest >= 0
    with pytest.raises(AssertionError, match='ray_dist'):
        _check(hit, faces.max(axis=1).astype(np.float32), nearest, faces)
    with pytest.raises(AssertionError, match='hit mismatch'):
        _check(np.ones_like(hit), np.where(hit, nearest, 0).astype(np.float32), nearest, faces)
