# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Raw-face mesh rays and independent C/closed-form coefficient checks.

Then the mesh ray kernel in the NKI simulator and as a trn2 compiled program.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.ray_mesh.reference import ray_mesh, ray_triangle
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.runtime import loader
from neuron_sim.types import Model, Option
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def reference_check(got, want, dtype):
    got, want = np.asarray(got), np.asarray(want, dtype=np.float64)
    testing.assert_fields({"hit": np.isfinite(got)}, {"hit": np.isfinite(want)}, "ray", dtype=dtype)
    testing.assert_fields({"ray_dist": np.where(np.isfinite(got), got, -1)},
                          {"ray_dist": np.where(np.isfinite(want), want, -1)}, "ray", dtype=dtype)


def coef_dist(m, mesh_id, pnt, vec):
    pnt, vec = np.broadcast_arrays(pnt, vec)
    features = np.concatenate((vec, np.cross(pnt, vec), pnt, np.ones((*pnt.shape[:-1], 1), dtype=pnt.dtype)),
                              axis=-1)
    values = (features @ mesh_coef(m, mesh_id)).reshape(*pnt.shape[:-1], -1, 5)
    edges, numerator, denominator = values[..., :3], values[..., 3], values[..., 4]
    valid = np.all(edges >= 0, axis=-1) | np.all(edges <= 0, axis=-1)
    valid &= np.abs(denominator) >= 1e-15
    dist = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    return np.min(np.where(valid & (dist >= 0), dist, np.asarray(np.inf, dtype=pnt.dtype)),
                  axis=-1, initial=np.inf)


def raw_model(dtype):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                         [0, 0, 2], [1, 0, 2], [0, 1, 2],
                         [2, 0, 2], [3, 0, 2], [3, 1, 2],
                         [0, 0, 4], [1, 0, 4], [0, 1, 4]], dtype=dtype)
    return Model(Option(), {"nmesh": 3, "nmeshface": 5},
                 {"mesh_vert": vertices,
                  "mesh_face": np.array([[0, 1, 2], [0, 1, 2], [3, 4, 5], [0, 0, 0], [6, 7, 8]]),
                  "mesh_vertadr": np.array([0, 3, 12]), "mesh_faceadr": np.array([0, 1, 5])}, {}, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("pnt,vec,want", [
    ([0.5, 0, 1], [0, 0, -1], 1),
    ([0, 0, 1], [0, 0, -1], 1),
    ([0.25, 0.25, -2], [0, 0, 2], 1),
    ([0.25, 0.25, 1], [1, 0, 0], np.inf),
    ([0.25, 0.25, 0], [1, 0, 0], np.inf),
    ([0.25, 0.25, 1], [0, 0, 1], np.inf),
    ([1, 1, 1], [0, 0, -1], np.inf),
    ([0.25, 0.25, 0], [0, 0, 1], 0),
    ([0.25, 0.25, 1], [0, 0, 0], np.inf),
])
def test_triangle_boundaries(dtype, pnt, vec, want):
    pnt, vec = np.asarray(pnt, dtype=dtype), np.asarray(vec, dtype=dtype)
    vertices = raw_model(dtype).mesh_vert[:3]
    basis = np.stack(_math.orthogonals(_math.normalize(vec)), axis=-1)
    reference_check(ray_triangle(*vertices, pnt, vec, basis), np.asarray(want), dtype)
    reference_check(ray_triangle(*vertices[::-1], pnt, vec, basis), np.asarray(want), dtype)
    reference_check(coef_dist(raw_model(dtype), 0, pnt, vec), np.asarray(want), dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_batch_raw_faces_and_nearest(dtype, nenv):
    m = raw_model(dtype)
    pnt = np.broadcast_to(np.array([[0.25, 0.25, 5], [2.5, 0.25, 5], [1.5, 0.25, 5]], dtype=dtype),
                          (nenv, 3, 3))
    offset = np.zeros((nenv, 1, 3), dtype=dtype)
    offset[:, 0, 2] = np.arange(nenv, dtype=dtype) / 4
    pnt = pnt + offset
    vec = np.array([0, 0, -2], dtype=dtype)
    want = np.array([0.5, 1.5, np.inf]) + offset[..., 2] / 2
    reference_check(ray_mesh(m, 1, pnt, vec), want, dtype)
    reference_check(coef_dist(m, 1, pnt, vec), want, dtype)
    assert mesh_coef(m, 1).shape == (10, 20)
    assert mesh_coef(m, 1).dtype == dtype
    assert mesh_coef(m, 1) is mesh_coef(m, 1)
    assert not mesh_coef(m, 1).flags.writeable
    assert mesh_coef(m, 2).shape == (10, 0)
    reference_check(ray_mesh(m, 2, pnt, vec), np.full((nenv, 3), np.inf), dtype)


@pytest.fixture
def mesh_reference():
    mjm = testing.model('ray')
    mjd = testing.staged(mjm, [mujoco.MjData(mjm)], 'mj_forward')[0]
    return mjm, mjd, loader.put_model(mjm)


def c_dist(mjm, mjd, geom_id, pnt, vec):
    rotation = mjd.geom_xmat[geom_id].reshape(3, 3)
    world_pnt = rotation @ pnt.astype(np.float64) + mjd.geom_xpos[geom_id]
    world_vec = rotation @ vec.astype(np.float64)
    dist = mujoco.mj_rayMesh(mjm, mjd, geom_id, world_pnt, world_vec)
    return dist if dist >= 0 else np.inf


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("geom_id,pnt,vec", [
    (4, [2, 2, 2], [-1, -1, -1]),
    (5, [4, 2, 2], [2, 1, 1]),
    (5, [4, 2, 2], [-2, -1, -1]),
])
def test_ray_mesh_mjx_cases(mesh_reference, dtype, geom_id, pnt, vec):
    mjm, mjd, m = mesh_reference
    rotation = mjd.geom_xmat[geom_id].reshape(3, 3)
    pnt = (rotation.T @ (np.array(pnt) - mjd.geom_xpos[geom_id])).astype(dtype)
    vec = np.asarray(vec, dtype=np.float64)
    vec = (rotation.T @ (vec / np.linalg.norm(vec))).astype(dtype)
    mesh_id = m.geom_dataid[geom_id]
    want = np.asarray(c_dist(mjm, mjd, geom_id, pnt, vec))
    reference_check(ray_mesh(m.cast(dtype), mesh_id, pnt, vec), want, dtype)
    reference_check(coef_dist(m.cast(dtype), mesh_id, pnt, vec), want, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("geom_id", [4, 5])
def test_thousand_random_rays(mesh_reference, dtype, geom_id):
    mjm, mjd, m = mesh_reference
    m = m.cast(dtype)
    rng = np.random.default_rng(538)
    mesh_id = m.geom_dataid[geom_id]
    start = m.mesh_vertadr[mesh_id]
    stop = start + m.mesh_vertnum[mesh_id]
    vertices = m.mesh_vert[start:stop]
    center = np.mean(vertices, axis=0)
    radius = np.max(np.linalg.norm(vertices - center, axis=-1))
    pnt = (center + rng.normal(size=(1000, 3)) * radius * 2).astype(dtype)
    vec = rng.normal(size=(1000, 3)).astype(dtype)
    vec[:500] = center - pnt[:500]
    vec /= np.linalg.norm(vec, axis=-1, keepdims=True)
    want = np.array([c_dist(mjm, mjd, geom_id, origin, direction)
                     for origin, direction in zip(pnt, vec, strict=True)])
    direct = ray_mesh(m, mesh_id, pnt, vec)
    coefficient = coef_dist(m, mesh_id, pnt, vec)
    assert np.count_nonzero(np.isfinite(want)) > 400
    assert np.count_nonzero(~np.isfinite(want)) > 100
    reference_check(direct, want, dtype)
    reference_check(coefficient, want, dtype)
    reference_check(coefficient, direct, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_triangle_cross_broadcast_and_degenerate(dtype):
    m = raw_model(dtype)
    vertices = m.mesh_vert[:6].reshape(2, 3, 3)
    pnt = np.array([0.25, 0.25, 5], dtype=dtype).reshape(1, 1, 3)
    vec = np.array([[0, 0, -1], [0, 0, -2], [0, 0, 1]], dtype=dtype).reshape(1, 3, 3)
    basis = np.stack(_math.orthogonals(_math.normalize(vec)), axis=-1)
    got = ray_triangle(vertices[:, None, 0], vertices[:, None, 1], vertices[:, None, 2], pnt, vec, basis)
    reference_check(got, np.array([[5, 2.5, np.inf], [3, 1.5, np.inf]]), dtype)
    reference_check(ray_triangle(vertices[0, 0], vertices[0, 0], vertices[0, 0], pnt, vec, basis),
                    np.full((1, 3), np.inf), dtype)


def layers(count):
    base = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], 'f')
    vertices = np.tile(base, (count, 1, 1))
    vertices[:, :, 2] = np.arange(count)[:, None]
    return Model(Option(), {'nmesh': 1, 'nmeshface': count},
                 {'mesh_vert': vertices.reshape(-1, 3), 'mesh_face': np.arange(3*count).reshape(count, 3),
                  'mesh_vertadr': np.array([0]), 'mesh_faceadr': np.array([0])}, {}, np.float32)


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    actual = actual[..., 0]
    hits = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~hits], np.inf)
    got = {'ray_dist': np.where(hits, actual, -1)}
    want = {'ray_dist': np.where(hits, expected, -1)}
    _testing.assert_kernel_fields('ray', 'ray', got, want)
    return np.abs(actual[hits] - expected[hits]).max(initial=0.)


def run(kernel, pnt, vec, compiled, folder):
    import nki

    from tests.support import kernel_contract_checks as _testing

    if not compiled:
        with _testing.simulator_only():
            return nki.simulate(kernel.function)(pnt, vec)
    compiler = compiled_support.fresh()
    neff, result = compiler.compile_trn2(kernel.function, pnt, vec, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('mesh_id', [0, 1], ids=['tetrahedron', 'dodecahedron'])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_random(mesh_id, compiled, tmp_path):
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    mjm = testing.model('ray')
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    model = loader.put_model(mjm).cast(np.float32)
    kernel = _ray_mesh.build(model, mesh_id=mesh_id)
    rng = np.random.default_rng(103 + mesh_id)
    pnt = rng.normal(size=(4096, 3)).astype('f')
    vec = rng.normal(size=pnt.shape).astype('f')
    vec[::2] = -pnt[::2]
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    features = np.column_stack((vec, np.cross(pnt, vec), pnt, np.ones(len(pnt))))
    edges = (features @ mesh_coef(model, mesh_id)).reshape(len(pnt), -1, 5)[:, :, :3]
    away = np.abs(edges).min(axis=(1, 2)) > 1e-4
    pnt, vec = (np.ascontiguousarray(array[away][:128].reshape(kernel.shapes[0])) for array in (pnt, vec))
    expected = ray_mesh(model, mesh_id, pnt, vec)
    assert 5 < np.isfinite(expected).sum() < 123
    geom = np.flatnonzero((mjm.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (mjm.geom_dataid == mesh_id)).item()
    rotation = mjd.geom_xmat[geom].reshape(3, 3)
    position = mjd.geom_xpos[geom]
    c_result = np.array([mujoco.mj_rayMesh(mjm, mjd, geom, rotation @ origin + position, rotation @ direction)
                         for origin, direction in zip(pnt.reshape(-1, 3), vec.reshape(-1, 3), strict=True)], 'f')
    actual = run(kernel, pnt, vec, compiled, tmp_path)
    check(actual, expected)
    check(actual, np.where(c_result >= 0, c_result, np.inf).reshape(expected.shape))


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
def test_block_and_tail(compiled, tmp_path):
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    model = layers(103)
    kernel = _ray_mesh.build(model)
    pnt = np.full(kernel.shapes[0], .25, 'f')
    pnt[:, :, :, 2] = 104
    pnt[1::4, :, :, 2] = -2
    pnt[3::4, :, :, 0] = 1.5
    vec = np.zeros_like(pnt)
    vec[:, :, :, 2] = -2
    vec[1::4] *= -1
    vec[2::4] = [1, 0, 0]
    actual = run(kernel, pnt, vec, compiled, tmp_path)
    check(actual, ray_mesh(model, 0, pnt, vec))
    check(actual.reshape(128, 1), np.tile(np.array([1, 1, np.inf, np.inf], 'f'), 32))


@pytest.mark.simulator
def test_forward_and_parallel_masks():
    import nki

    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    model = layers(1)
    kernel = _ray_mesh.build(model)
    pnt = np.full(kernel.shapes[0], .25, 'f')
    pnt[::4, ..., 2] = 0
    vec = np.zeros_like(pnt)
    vec[..., 2] = np.tile([-1, -1e-16, 0, 1], 32).reshape(128, 1, 1)
    actual = nki.simulate(kernel.function)(pnt, vec)
    check(actual, ray_mesh(model, 0, pnt, vec))
    np.testing.assert_array_equal(actual.ravel(), np.tile([0, np.inf, np.inf, np.inf], 32))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_tiles(nenv):
    import nki

    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    model = layers(1)
    group = 4
    kernel = _ray_mesh.build(model, G=group)
    rng = np.random.default_rng(nenv)
    for start in range(0, nenv, group):
        valid = min(nenv-start, group)
        pnt = rng.uniform(.1, .4, kernel.shapes[0]).astype('f')
        vec = np.zeros_like(pnt)
        vec[..., 2] = -1
        expected = ray_mesh(model, 0, pnt, vec)
        result = nki.simulate(kernel.function)(pnt, vec)
        check(result[:, :valid], expected[:, :valid])
        if valid < group:
            vec[:, valid:] *= -1
            changed = nki.simulate(kernel.function)(pnt, vec)
            np.testing.assert_array_equal(result[:, :valid], changed[:, :valid])


@pytest.mark.simulator
def test_empty_mesh():
    import nki

    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    model = layers(0)
    kernel = _ray_mesh.build(model)
    zeros = np.zeros(kernel.shapes[0], 'f')
    check(nki.simulate(kernel.function)(zeros, zeros), ray_mesh(model, 0, zeros, zeros))


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        assert _testing.check_capacity('_ray_mesh', 'ray', group) > 0
        for count in (4, 36, 103):
            kernel = _ray_mesh.build(layers(count), G=group)
            assert kernel.sbuf_peak <= _conv.CAPACITY
    with pytest.raises(_conv.CapacityError, match='T=103, G=128: .*212984'):
        _ray_mesh.build(layers(103), G=128)
