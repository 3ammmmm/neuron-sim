"""Freeze raw triangle soups and replay the two outputs of the mesh ray kernel independently."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import Model, Option
from tests.primitives.test_ray_mesh import run

MODULE = 'tests.primitives.test_ray_triangle_mesh_replay'


def model(vertices):
    faces = np.arange(vertices.size // 3, dtype=np.int32).reshape(-1, 3)
    return Model(Option(), {'nmesh': 1, 'nmeshface': len(faces)},
                 {'mesh_vert': vertices.reshape(-1, 3), 'mesh_face': faces,
                  'mesh_vertadr': np.array([0]), 'mesh_faceadr': np.array([0])}, {}, np.float32)


def freeze(path, nface, nenv):
    import mujoco

    from neuron_sim.primitives.ray_mesh.reference import ray_mesh

    vertices = np.tile([[0, 0, .1], [1, 0, .1], [0, 1, .1]], (nface, 1, 1)).astype(np.float32)
    vertices[1:, :, 2] = 1.3
    index = np.arange(nenv)
    pnt = np.column_stack((np.where(index % 3 == 1, .8, .24), np.full(nenv, .33),
                           np.where(index % 3 == 2, -2, 4) + (index % 131) * .002)).astype(np.float32)
    vec = np.zeros_like(pnt)
    vec[:, :2] = [.03, -.01]
    vec[:, 2] = np.where(index % 3 == 2, 1.3, -1.7)
    mesh = model(vertices)
    dist = ray_mesh(mesh, 0, pnt, vec)
    hit = np.isfinite(dist)
    c_dist = np.array([mujoco.mju_raySkin(nface, len(mesh.mesh_vert), mesh.mesh_face, mesh.mesh_vert,
                                          origin.astype(np.float64), direction.astype(np.float64), None)
                       for origin, direction in zip(pnt, vec, strict=True)])
    np.testing.assert_array_equal(hit, index % 3 != 1)
    np.testing.assert_array_equal(hit, c_dist >= 0)
    testing.assert_fields({'ray_dist': np.where(hit, dist, -1)}, {'ray_dist': c_dist}, 'ray', 'ray', np.float32)
    np.savez(path, vertices=vertices, pnt=pnt, vec=vec, hit=hit, dist=dist, c_dist=c_dist)


def probe(vertices, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    cx = _conv.Context(group)
    origin, direction = cx.temp(1, 3), cx.temp(1, 3)
    hit, dist = _ray_mesh.emit_ray_mesh_hit(cx, origin, direction, mesh_coef(model(vertices), 0))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = hit.slot, dist.slot

    @nki.jit
    def kernel(pnt, vec):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=pnt)
        nisa.dma_copy(dst=slots[1], src=vec)
        _ray_mesh.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            field = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[slot])
            result.append(field)
        return tuple(result)

    cx.instructions['DMA'] += 4
    return _conv.Kernel('mesh_hit_probe', ('pnt', 'vec'), ('hit', 'dist'), group, cx.instructions,
                        cx.peak, kernel, shapes[:2])


def replay(path, backend):
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        vertices, pnt, vec = (packet[key] for key in ('vertices', 'pnt', 'vec'))
        assert vertices.dtype == pnt.dtype == vec.dtype == np.float32
        nenv = len(pnt)
        group = (nenv + 127) // 128
        rows = (np.arange(128 * group) % nenv).reshape(128, group, 1)
        kernel = probe(vertices, group)
        with TemporaryDirectory() as folder:
            hit, dist = run(kernel, pnt[rows], vec[rows], backend == 'compiled', folder)
        assert hit.shape == dist.shape == (128, group, 1, 1)
        hit, dist = hit.ravel()[:nenv], dist.ravel()[:nenv]
        valid = packet['hit']
        np.testing.assert_array_equal(hit, valid, err_msg='hit mismatch')
        for key in ('dist', 'c_dist'):
            expected = packet[key][valid].astype(np.float32)
            _testing.assert_kernel_fields('ray', 'ray', {'ray_dist': dist[valid]}, {'ray_dist': expected})


def run_replay(path, backend):
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2])')
    return subprocess.run([sys.executable, '-c', code, str(path), backend],
                          cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=False)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nface,nenv', [(1, 1), (1, 7), (2, 129)])
def test_frozen_replay(tmp_path, nface, nenv):
    path = tmp_path / 'rays.npz'
    freeze(path, nface, nenv)
    for backend in ('nki', 'compiled'):
        result = run_replay(path, backend)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'compiled'])
@pytest.mark.parametrize('mutation,error', [('far_only', 'AssertionError: ray_dist:'), ('origin', 'hit mismatch')])
def test_changed_input(tmp_path, backend, mutation, error):
    path = tmp_path / 'rays.npz'
    freeze(path, 2, 7)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if mutation == 'far_only':
        changed['vertices'] = changed['vertices'][:1]
    else:
        changed['pnt'][0, 0] = 2
    np.savez(path, **changed)
    result = run_replay(path, backend)
    assert result.returncode == 1, result.stdout + result.stderr
    assert error in result.stderr, result.stderr
