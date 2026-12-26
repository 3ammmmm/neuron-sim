"""Freeze world-space cylinder rays; replay the independent hit and t ports of the ray kernel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled
from tests.primitives.test_ray_extra import check, pack


def inputs(nenv, dtype):
    center = np.array([1.23, -2.17, .41])
    rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    size = np.array([.83, 1.37, 0.])
    index = np.arange(nenv)
    case = index % 3
    points = np.array([[2., .15, .21], [.16, -.18, 4.9], [2., .15, 2.1]])[case]
    vectors = np.array([[-1., 0., 0.], [0., 0., -1.], [-1., 0., 0.]])[case]
    points[:, 2] *= np.where(index // 3 % 2, -1, 1)
    vectors[:, 2] *= np.where(index // 3 % 2, -1, 1)
    vectors *= (1.11 + .001 * index[:, None])
    return {key: value.astype(dtype) for key, value in
            dict(center=center, rotation=rotation, size=size, origin=points @ rotation.T + center,
                 direction=vectors @ rotation.T).items()}


def local_rays(packet):
    return ((packet['origin'] - packet['center']) @ packet['rotation'],
            packet['direction'] @ packet['rotation'])


def reference(packet):
    import mujoco

    from neuron_sim.primitives.ray_extra.reference import ray_cylinder
    from tests.primitives.test_ray_extra_reference import check as check_c

    point, direction = local_rays(packet)
    distance = ray_cylinder(packet['size'], point, direction)
    center, rotation, size, origins, vectors = (packet[key].astype(np.float64) for key in
                                               ('center', 'rotation', 'size', 'origin', 'direction'))
    c_distance = np.array([mujoco.mju_rayGeom(center, rotation.ravel(), size, origin, vector,
                                              mujoco.mjtGeom.mjGEOM_CYLINDER)
                           for origin, vector in zip(origins, vectors, strict=True)])
    misses = np.arange(len(point)) % 3 == 2
    np.testing.assert_array_equal(np.isposinf(distance), misses)
    np.testing.assert_array_equal(c_distance[misses], -1.)
    check_c(distance, np.where(c_distance == -1, np.inf, c_distance), point.dtype)
    return dict(distance=distance, hit=np.isfinite(distance), c_distance=c_distance)


def freeze(path, nenv):
    packet = inputs(nenv, np.float32)
    np.savez(path, **packet, **reference(packet))


def probe(size, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra

    context = _conv.Context(group)
    point, direction = context.temp(3, 1), context.temp(3, 1)
    hit, distance = _ray_extra.emit_ray_cylinder_hit(context, point, direction, (tuple(size.tolist()),))
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    hit_slot, distance_slot = hit.slot, distance.slot

    @nki.jit
    def kernel(origins, vectors):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=origins)
        nisa.dma_copy(dst=slots[1], src=vectors)
        _ray_extra.execute_ops(slots, ops)
        valid = nl.ndarray(shapes[hit_slot], nl.float32, buffer=nl.shared_hbm)
        result = nl.ndarray(shapes[distance_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=valid, src=slots[hit_slot])
        nisa.dma_copy(dst=result, src=slots[distance_slot])
        return valid, result

    return kernel, context.peak


def replay(path, backend):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        point, direction = local_rays(packet)
        count = len(point)
        group = (count + 127) // 128
        rows = np.arange(128 * group) % count
        ports = pack(point[rows], direction[rows])
        kernel, peak = probe(packet['size'], group)
        if backend == 'compiled':
            compiler = compiled.namespace()
            with TemporaryDirectory() as folder:
                neff, outputs = compiler['compile_trn2'](kernel, *ports, artifacts_dir=folder, simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
        elif backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel)(*ports)
        else:
            raise ValueError(backend)
        valid, actual = outputs
        assert valid.shape == actual.shape == (128, group, 1, 1)
        assert valid.dtype == actual.dtype == np.float32
        valid, actual = valid.ravel()[:count], actual.ravel()[:count]
        np.testing.assert_array_equal(valid, packet['hit'], err_msg='hit bit mismatch')
        c_distance = packet['c_distance']
        for _name, expected in [('reference', packet['distance']), ('C', np.where(c_distance == -1, np.inf, c_distance))]:
            check(actual, expected.astype(np.float32))


@pytest.fixture(scope='module', params=[1, 7, 129])
def frozen(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('cylinder') / 'rays.npz'
    freeze(path, request.param)
    return path


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_replay(frozen, backend):
    replay(frozen, backend)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_witnesses(dtype):
    packet = inputs(7, dtype)
    distance = reference(packet)['distance']
    point, direction = local_rays(packet)
    radius, height = packet['size'][:2]
    side, cap = distance[::3], distance[1::3]
    assert 0 < side.min() <= side.max() < cap.min()
    side_point = point[::3] + side[:, None] * direction[::3]
    cap_point = point[1::3] + cap[:, None] * direction[1::3]
    np.testing.assert_allclose(np.linalg.norm(side_point[:, :2], axis=1), radius, rtol=8*np.finfo(dtype).eps)
    assert np.all(abs(side_point[:, 2]) < height / 2)
    np.testing.assert_array_equal(direction[1::3, :2], 0)
    np.testing.assert_allclose(abs(cap_point[:, 2]), height, rtol=8*np.finfo(dtype).eps)
    assert np.all(np.linalg.norm(cap_point[:, :2], axis=1) < radius / 2)


@pytest.mark.simulator
def test_no_caps_rejected(monkeypatch, tmp_path):
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra

    path = tmp_path / 'rays.npz'
    freeze(path, 7)
    monkeypatch.setattr(_ray_extra._Math, 'moving', lambda work, value: work.const(value, 0.))
    with pytest.raises(AssertionError, match='hit bit mismatch'):
        replay(path, 'nki')


@pytest.mark.simulator
def test_swapped_distances_rejected(tmp_path):
    path = tmp_path / 'rays.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as frozen:
        packet = dict(frozen)
    packet['distance'][[0, 1]] = packet['distance'][[1, 0]]
    np.savez(path, **packet)
    with pytest.raises(AssertionError, match='ray_dist:'):
        replay(path, 'nki')
