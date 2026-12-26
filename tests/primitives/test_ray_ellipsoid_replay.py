"""Freeze world-space rays and replay a single ellipsoid without rebuilding the reference."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import compiled
from tests.support import fixtures as testing

MODULE = 'tests.primitives.test_ray_ellipsoid_replay'


def freeze(path):
    import mujoco

    from neuron_sim.primitives.ray_prim.reference import ray_ellipsoid

    model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom type="ellipsoid" '
                                           'size="1.37 .71 .43" pos=".23 -.17 .31"/></worldbody></mujoco>')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    size = model.geom_size.astype(np.float32)
    pos = data.geom_xpos[0].astype(np.float32)
    angle = np.deg2rad(53)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotated = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    mat = np.array([np.eye(3), rotated, rotated], np.float32)
    pnt = np.array([[-2.1, -.03, .39], [-2.1, -.03, .39], [-2.1, -.03, 1.4]], np.float32)
    vec = np.tile(np.array([1., 0., 0.], np.float32), (len(pnt), 1))
    hit, dist = [], []
    model.geom_size[:] = size
    data.geom_xpos[0] = pos
    for matrix, origin, direction in zip(mat, pnt, vec, strict=True):
        data.geom_xmat[0] = matrix.ravel()
        geomid = np.empty(1, np.int32)
        dist.append(mujoco.mj_ray(model, data, origin.astype('d'), direction.astype('d'), None, True, -1, geomid))
        hit.append(geomid[0] == 0)
    np.testing.assert_array_equal(hit, [True, True, False])
    assert 0 < dist[0] < dist[1] and dist[2] == -1

    def local(vectors):
        return np.einsum('eji,ej->ei', mat, vectors)

    numpy_ref = ray_ellipsoid(size, local(pnt - pos), local(vec))
    testing.assert_fields({'ray_dist': numpy_ref}, {'ray_dist': np.array(dist)}, 'ray', 'ray', np.float32)
    np.savez(path, size=size, pos=pos, mat=mat, pnt=pnt, vec=vec, hit=hit, dist=dist)


def probe(size, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    cx = _conv.Context(group)
    pnt, vec, pos, mat = (cx.temp(1, width) for width in (3, 3, 3, 9))
    offset = cx.binary('sub', pnt, pos)
    local = []
    for vector in (offset, vec):
        transformed = _math.emit_mat_t_vec(cx, mat, vector)
        packed = cx.temp(3, 1)
        for axis in range(3):
            cx.issue('copy', packed.rows(axis, 1), transformed.cols(axis))
        cx.release(transformed)
        local.append(packed)
    cx.release(offset)
    hit, value = _ray_prim.emit_ray_ellipsoid_hit(cx, *local, size)
    dist = cx.select(hit, value, -1.)
    ops, shapes = tuple(cx.ops), tuple(cx.shapes)
    outputs = hit.slot, dist.slot

    @nki.jit
    def kernel(pnt, vec, pos, mat):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((pnt, vec, pos, mat)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    cx.instructions['DMA'] += 6
    return kernel


def replay(path, backend, count):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        size, pos, mat, pnt, vec = (packet[key] for key in ('size', 'pos', 'mat', 'pnt', 'vec'))
        assert size.dtype == pos.dtype == mat.dtype == pnt.dtype == vec.dtype == np.float32
        group = (count + 127) // 128
        rows = np.arange(128 * group).reshape(128, group, 1) % count % len(pnt)
        origins = pnt[rows]
        inputs = (origins, vec[rows], np.broadcast_to(pos, origins.shape).copy(), mat.reshape(-1, 9)[rows])
        kernel = probe(size, group)
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel)(*inputs)
        else:
            compiler = compiled.namespace()
            with TemporaryDirectory() as folder:
                neff, outputs = compiler['compile_trn2'](kernel, *inputs, artifacts_dir=folder, simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
        assert all(field.shape == (128, group, 1, 1) for field in outputs)
        hit, dist = (field.ravel()[:count] for field in outputs)
        valid = rows.ravel()[:count]
        np.testing.assert_array_equal(hit, packet['hit'][valid], err_msg='hit mismatch')
        reference = packet['dist'][valid]
        _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': dist}, {'ray_dist': reference.astype(np.float32)})


def run_replay(path, backend, count):
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))')
    return subprocess.run([sys.executable, '-c', code, str(path), backend, str(count)],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_replay(tmp_path, backend, count):
    path = tmp_path / 'ellipsoid.npz'
    freeze(path)
    result = run_replay(path, backend, count)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('mutation', ['ignore_rotation', 'swap_axes'])
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
def test_changed_input(tmp_path, backend, mutation):
    path = tmp_path / 'ellipsoid.npz'
    freeze(path)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if mutation == 'ignore_rotation':
        changed['mat'][:] = np.eye(3)
    else:
        changed['size'] = changed['size'][:, [1, 0, 2]]
    corrupted = tmp_path / 'changed.npz'
    np.savez(corrupted, **changed)
    result = run_replay(corrupted, backend, 7)
    assert result.returncode == 1 and 'AssertionError: ray_dist:' in result.stderr, result.stdout + result.stderr
