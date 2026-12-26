"""Freeze world-space rays and replay only the capsule primitive of the ray kernel."""

from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_render import RAY_MISS_T
from tests.primitives.test_ray_mesh import run


def c_reference(pos, mat, size, point, direction):
    pos, mat, size, point, direction = (np.asarray(value, np.float64) for value in (pos, mat, size, point, direction))
    return np.array([mujoco.mju_rayGeom(pos, mat.ravel(), size, origin, vec, mujoco.mjtGeom.mjGEOM_CAPSULE)
                     for origin, vec in zip(point, direction, strict=True)])


def freeze(path, nenv):
    pos = np.array([1.23, -.76, .49])
    mat = np.empty(9)
    quat = np.array([.81, .23, -.41, .35])
    mujoco.mju_quat2Mat(mat, quat / np.linalg.norm(quat))
    mat = mat.reshape(3, 3)
    size = np.array([.62, 1.17, 0.])
    index = np.arange(nenv)
    kind = index % 3
    local = np.array([[1.8, .11, .22], [.14, -.08, 4.2], [2., 1.4, .34]])[kind]
    local[:, 0] += .001 * index
    vectors = np.array([[-1., 0., .03], [.02, .01, -1.], [-1., 0., .02]])[kind]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    raw = (pos, mat, size, pos + local @ mat.T, vectors @ mat.T)
    dist64 = c_reference(*raw)
    rounded = tuple(value.astype(np.float32) for value in raw)
    dist32 = c_reference(*rounded).astype(np.float32)
    for dist in (dist64, dist32):
        np.testing.assert_array_equal(dist >= 0, kind != 2)
        impact_z = local[:, 2] + dist * vectors[:, 2]
        assert np.all(abs(impact_z[kind == 0]) < size[1])
        assert np.all(impact_z[kind == 1] > size[1])
    testing.assert_fields({'ray_dist': dist32}, {'ray_dist': dist64}, 'ray', 'ray', np.float32)
    np.savez(path, **dict(zip(('pos', 'mat', 'size', 'point', 'direction'), raw, strict=True)),
             hit=dist32 >= 0, dist32=dist32, dist64=dist64)


def probe(group, size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    cx = _conv.Context(group)
    point, direction = cx.temp(3, 1), cx.temp(3, 1)
    hit, candidate = _ray_prim.emit_ray_capsule_hit(cx, point, direction, size[None, :])
    dist = cx.select(hit, candidate, float(RAY_MISS_T))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = hit.slot, dist.slot

    @nki.jit
    def kernel(ray_point, ray_direction):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=ray_point)
        nisa.dma_copy(dst=slots[1], src=ray_direction)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            field = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[slot])
            result.append(field)
        return tuple(result)

    cx.instructions['DMA'] += 4
    return _conv.Kernel('capsule_probe', ('point', 'direction'), ('hit', 'dist'), group, cx.instructions,
                        cx.peak, kernel, shapes[:2])


def replay(path, backend):
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        pos, mat, size, point, direction = (packet[name].astype(np.float32)
                                            for name in ('pos', 'mat', 'size', 'point', 'direction'))
        local = (point - pos) @ mat
        vec = direction @ mat
        count = len(local)
        group = (count + 127) // 128
        rows = (np.arange(128 * group) % count).reshape(128, group)
        kernel = probe(group, size)
        with TemporaryDirectory() as folder:
            hit, dist = run(kernel, local[rows, :, None], vec[rows, :, None], backend == 'compiled', folder)
        assert hit.shape == dist.shape == (128, group, 1, 1)
        assert hit.dtype == dist.dtype == np.float32
        hit, dist = hit.ravel()[:count], dist.ravel()[:count]
        valid = packet['hit']
        np.testing.assert_array_equal(hit, valid, err_msg='hit bit mismatch')
        np.testing.assert_array_equal(dist[~valid], RAY_MISS_T)
        expected = packet['dist32'][valid]
        _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': dist[valid]}, {'ray_dist': expected})


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_frozen_capsule(tmp_path, nenv, backend):
    path = tmp_path / 'capsule.npz'
    freeze(path, nenv)
    replay(path, backend)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_swapped_hits_rejected(tmp_path, backend):
    path = tmp_path / 'capsule.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        swapped = dict(packet)
    for name in ('point', 'direction'):
        swapped[name][[0, 1]] = swapped[name][[1, 0]]
    np.savez(path, **swapped)
    with pytest.raises(AssertionError, match='ray_dist:'):
        replay(path, backend)
