"""Mesh bounds of the path tracer: candidate rows equal to the nonzeros of the dense two-level formula, their
front-to-back order, local rays, conservative tiles against exact triangle hits, rays that point away or end
early, axis-parallel rays, chunked evaluation, scenes without meshes, input checks, and the kernel against the
reference in the NKI simulator.
"""

import dataclasses
import math

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.ray_mesh.reference import ray_mesh, ray_triangle
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.primitives.vector_math import reference as vector_math
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import reference
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds.static import BINDING, MeshBounds
from neuron_sim.render.pathtrace.pathtrace_scene import host
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, TILE
from neuron_sim.runtime import loader

CAMERA = '<camera name="eye" pos="0 -6 1" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'


def blob(lat=10, lon=14, scale=(1., .6, .4)):
    """Vertex and face strings of a closed ellipsoid with outward winding: 2 lon + 2 lon (lat - 2) faces."""
    vertices = [(0., 0., scale[2]), (0., 0., -scale[2])]
    for i in range(1, lat):
        theta = math.pi * i / lat
        for j in range(lon):
            phi = 2 * math.pi * j / lon
            vertices.append((scale[0] * math.sin(theta) * math.cos(phi), scale[1] * math.sin(theta) * math.sin(phi),
                             scale[2] * math.cos(theta)))

    def ring(i, j):
        return 2 + (i - 1) * lon + j % lon

    faces = []
    for j in range(lon):
        faces.append((0, ring(1, j), ring(1, j + 1)))
        faces.append((1, ring(lat - 1, j + 1), ring(lat - 1, j)))
        for i in range(1, lat - 1):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            faces += [(a, c, d), (a, d, b)]
    vertex = ' '.join(f'{x:.9g} {y:.9g} {z:.9g}' for x, y, z in vertices)
    face = ' '.join(f'{a} {b} {c}' for a, b, c in faces)
    return vertex, face


VERTEX, FACE = blob()
ASSETS = f'<mesh name="blob" vertex="{VERTEX}" face="{FACE}"/>'
SCENES = {
    'one': '<geom name="solo" type="mesh" mesh="blob" pos=".3 -.2 .5" euler="10 -20 35"/>',
    'two': ('<geom name="floor" type="plane" size="5 5 .1"/>'
            '<geom name="ball" type="sphere" size=".2" pos="0 2 .2"/>'
            '<geom name="a" type="mesh" mesh="blob" pos="-1.5 0 .5"/>'
            '<geom name="b" type="mesh" mesh="blob" pos="1.5 .3 .6" euler="30 50 70"/>'),
    'none': ('<geom name="floor" type="plane" size="5 5 .1"/>'
             '<geom name="crate" type="box" size=".3 .3 .3" pos="0 0 .3"/>'),
}


def build(name):
    """``(mjm, m, scene)`` of one of the ``SCENES``; a fresh model every call."""
    asset = f'<asset>{ASSETS}</asset>' if name != 'none' else ''
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco>{asset}<worldbody>{CAMERA}{SCENES[name]}</worldbody></mujoco>')
    m = loader.put_model(mjm)
    return mjm, m, host.scene(m)


def rotation(rng):
    quat = rng.normal(size=4)
    quat /= np.linalg.norm(quat)
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def poses(mjm, nenv, rng):
    """Geom poses of ``nenv`` environments: the model pose, then the whole scene moved rigidly at random."""
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    xpos, xmat = np.array(mjd.geom_xpos), np.array(mjd.geom_xmat).reshape(-1, 3, 3)
    positions, matrices = [xpos], [xmat]
    for _ in range(1, nenv):
        turn, shift = rotation(rng), rng.uniform(-1, 1, 3)
        positions.append(xpos @ turn.T + shift)
        matrices.append(turn @ xmat)
    return np.stack(positions), np.stack(matrices)


def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def aimed(rng, scene, geom_xpos, nray, radius=4., spread=.6):
    """Rays from a sphere of ``radius`` around a random mesh geom towards points near its centre."""
    nenv = geom_xpos.shape[0]
    pick = rng.integers(len(scene.mesh_geoms), size=(nenv, nray))
    centre = geom_xpos[np.arange(nenv)[:, None], scene.mesh_geoms[pick]]
    origin = centre + radius * unit(rng.normal(size=(nenv, nray, 3)))
    target = centre + rng.uniform(-spread, spread, size=(nenv, nray, 3))
    return origin, unit(target - origin)


def direct_local(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec):
    """``R^T (p - c)`` and ``R^T v`` per environment and mesh geom, written out directly."""
    nenv, nray = ray_pnt.shape[:2]
    shape = (nenv, nray, len(scene.mesh_geoms), 3)
    local_pnt, local_vec = np.zeros(shape), np.zeros(shape)
    for env in range(nenv):
        for k, geom in enumerate(scene.mesh_geoms):
            matrix, centre = geom_xmat[env, geom], geom_xpos[env, geom]
            local_pnt[env, :, k] = (ray_pnt[env] - centre) @ matrix
            local_vec[env, :, k] = ray_vec[env] @ matrix
    return local_pnt, local_vec


def owners(scene):
    """``{(instance, global face): instance tile}``."""
    result = {}
    for tile, (instance, table) in enumerate(zip(scene.tile_instance, scene.tile_table, strict=True)):
        for face in scene.tile_face[table]:
            if face >= 0:
                result[int(instance), int(face)] = tile
    return result


def face_hits(m, scene, k, local_pnt, local_vec):
    """Distances ``(n, nface)`` of local rays to every face of instance ``k`` (inf: miss) and its first face."""
    mesh = int(scene.mesh_ids[k])
    start = int(m.mesh_faceadr[mesh])
    count = mesh_coef(m, mesh).shape[1] // 5
    corners = np.asarray(scene.corner_vertex[start:start + count], np.float64)
    basis = np.stack(vector_math.orthogonals(vector_math.normalize(local_vec)), axis=-1)
    dist = ray_triangle(corners[:, 0], corners[:, 1], corners[:, 2], local_pnt[:, None], local_vec[:, None],
                        basis[:, None])
    np.testing.assert_allclose(dist.min(axis=1), ray_mesh(m, mesh, local_pnt, local_vec), rtol=1e-12)
    return dist, start


def dense_formula(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """The dense two-level test over every (env, ray, instance tile), written out here as the oracle.

    Returns ``(local_pnt, local_vec, mask, entry)`` with shapes ``(nenv, nray, nmg, 3)`` twice and
    ``(nenv, nray, ninst)`` twice: the local rays of every lane and mesh geom, the candidate mask and the entry
    distance (``MISS`` off the mask). The local transform sums ``R[i, j] x_i`` in the order i = 0, 1, 2.
    """
    nenv, nray = valid.shape
    ngeom = len(scene.geom_type)
    geom_xmat = np.asarray(geom_xmat).reshape(nenv, ngeom, 3, 3)
    dtype = np.result_type(geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max)
    geoms = np.asarray(scene.mesh_geoms)
    lane = valid[..., None]
    point = np.where(lane, ray_pnt, 0).astype(dtype)
    vector = np.where(lane, ray_vec, 0).astype(dtype)
    limit = np.where(valid, t_max, 0).astype(dtype)
    center = np.asarray(geom_xpos)[:, geoms].astype(dtype)
    rotation = geom_xmat[:, geoms].astype(dtype)[:, None]

    def local(x):
        return x[..., 0, None] * rotation[..., 0, :] + x[..., 1, None] * rotation[..., 1, :] \
            + x[..., 2, None] * rotation[..., 2, :]

    local_pnt = local(point[:, :, None, :] - center[:, None])
    local_vec = local(np.broadcast_to(vector[:, :, None, :], local_pnt.shape))
    moving = local_vec != 0
    with np.errstate(divide='ignore', over='ignore'):
        inverse = np.where(moving, np.clip(1 / np.where(moving, local_vec, 1), -MISS, MISS), MISS).astype(dtype)

    def slab(box, pnt, inv, length):
        with np.errstate(over='ignore', invalid='ignore'):
            t0 = (box[:, 0] - pnt) * inv
            t1 = (box[:, 1] - pnt) * inv
        near, far = np.minimum(t0, t1).max(axis=-1), np.maximum(t0, t1).min(axis=-1)
        entry = np.maximum(near, 0)
        return (near <= far) & (far >= 0) & (entry < length), entry

    passed, _ = slab(np.asarray(scene.mesh_aabb).astype(dtype), local_pnt, inverse, limit[..., None])
    instance = np.asarray(scene.tile_instance)
    hit, entry = slab(np.asarray(scene.tile_aabb).astype(dtype), local_pnt[:, :, instance], inverse[:, :, instance],
                      limit[..., None])
    mask = hit & passed[:, :, instance] & lane
    return local_pnt, local_vec, mask, np.where(mask, entry, MISS).astype(dtype)


def formula_rows(scene, *arrays):
    """The nonzeros of ``dense_formula`` as rows sorted by (env, ray, entry, tile): a ``MeshBounds``."""
    local_pnt, local_vec, mask, entry = dense_formula(scene, *arrays)
    env, ray, tile = np.nonzero(mask)
    value = entry[env, ray, tile]
    order = np.lexsort((tile, value, ray, env))
    env, ray, tile, value = env[order], ray[order], tile[order], value[order]
    instance = np.asarray(scene.tile_instance)[tile]
    return MeshBounds(env, ray, tile, value, local_pnt[env, ray, instance], local_vec[env, ray, instance])


def dense(bounds, nenv, nray, ninst):
    """``(mask, entry)`` arrays ``(nenv, nray, ninst)`` of candidate rows (``MISS`` off the mask)."""
    mask = np.zeros((nenv, nray, ninst), bool)
    entry = np.full((nenv, nray, ninst), MISS)
    mask[bounds.env, bounds.ray, bounds.tile] = True
    entry[bounds.env, bounds.ray, bounds.tile] = bounds.entry
    return mask, entry


def assert_same_rows(got, want):
    for name in MeshBounds._fields:
        np.testing.assert_array_equal(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), err_msg=name)


def check_conservative(m, scene, bounds, local_pnt, local_vec, t_max, valid):
    """Every face hit before ``t_max`` keeps its tile, entered no later than the hit; returns the hit count."""
    owner = owners(scene)
    nenv, nray = valid.shape
    mask, entries = dense(bounds, nenv, nray, len(scene.tile_instance))
    hits = 0
    for k in range(len(scene.mesh_geoms)):
        dist, start = face_hits(m, scene, k, local_pnt[:, :, k].reshape(-1, 3), local_vec[:, :, k].reshape(-1, 3))
        before = np.isfinite(dist) & (dist < t_max.reshape(-1, 1)) & valid.reshape(-1, 1)
        for row, face in zip(*np.nonzero(before), strict=True):
            env, ray = divmod(int(row), nray)
            tile = owner[k, start + int(face)]
            assert mask[env, ray, tile], (env, ray, k, face)
            assert entries[env, ray, tile] <= dist[row, face] + 1e-9
        hits += int(before.sum())
    return hits


def run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """Reference rows and their dense mask and entry."""
    bounds = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    return bounds, *dense(bounds, *valid.shape, len(scene.tile_instance))


def batch(name, nenv=2, nray=160, seed=0):
    rng = np.random.default_rng(seed)
    mjm, m, scene = build(name)
    geom_xpos, geom_xmat = poses(mjm, nenv, rng)
    ray_pnt, ray_vec = aimed(rng, scene, geom_xpos, nray)
    t_max = np.where(rng.random((nenv, nray)) < .5, MISS, rng.uniform(.5, 6., (nenv, nray)))
    valid = rng.random((nenv, nray)) < .9
    return m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid


# Scene tables used by the stage


def test_binding_and_result_fields():
    assert BINDING.reads == ('geom_xpos', 'geom_xmat', 'ray_pnt', 'ray_vec', 't_max')
    assert BINDING.writes == MeshBounds._fields == ('env', 'ray', 'tile', 'entry', 'local_pnt', 'local_vec')


def test_scenes_have_several_tiles_and_share_tables():
    _, m, scene = build('two')
    assert len(scene.mesh_geoms) == 2 and scene.mesh_ids[0] == scene.mesh_ids[1]
    count = mesh_coef(m, int(scene.mesh_ids[0])).shape[1] // 5
    per_instance = -(-count // TILE)
    assert per_instance >= 2
    assert list(scene.instance_start) == [0, per_instance, 2 * per_instance]
    first, second = (scene.tile_table[scene.instance_start[k]:scene.instance_start[k + 1]] for k in range(2))
    np.testing.assert_array_equal(first, second)


# Candidate rows against the dense formula


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('name,seed', [('one', 0), ('one', 1), ('two', 2), ('two', 3), ('two', 4)])
def test_rows_equal_the_nonzeros_of_the_dense_formula(name, seed, dtype):
    m, scene, *arrays, valid = batch(name, nenv=3, nray=150, seed=seed)
    arrays = [np.asarray(array, dtype) for array in arrays]
    got = reference.mesh_bounds(scene, *arrays, valid)
    want = formula_rows(scene, *arrays, valid)
    assert 0 < len(want.env) < valid.sum() * len(scene.tile_instance)
    assert_same_rows(got, want)
    for field in ('env', 'ray', 'tile'):
        assert getattr(got, field).dtype == np.int32
    for field in ('entry', 'local_pnt', 'local_vec'):
        assert getattr(got, field).dtype == dtype
    assert got.local_pnt.shape == got.local_vec.shape == (len(got.env), 3)


def test_rows_run_front_to_back_per_ray():
    m, scene, *arrays, valid = batch('two', nenv=2, nray=300, seed=5)
    bounds = reference.mesh_bounds(scene, *arrays, valid)
    assert len(bounds.env) > 100
    order = np.lexsort((bounds.tile, bounds.entry, bounds.ray, bounds.env))
    np.testing.assert_array_equal(order, np.arange(len(order)))
    # The rows of a ray are consecutive and their entries do not decrease.
    lane = bounds.env.astype(np.int64) * valid.shape[1] + bounds.ray
    assert np.all(np.diff(lane) >= 0)
    same = np.diff(lane) == 0
    assert same.any() and np.all(np.diff(bounds.entry)[same] >= 0)
    # Rays with several candidates exist, so the order matters.
    assert np.bincount(lane).max() > 1


def test_equal_entries_go_to_the_smaller_tile():
    """Rays that start inside every tile box of an instance enter them all at 0: the rows follow the tile index."""
    rng = np.random.default_rng(12)
    mjm, m, scene = build('one')
    ngeom = len(scene.geom_type)
    geom_xpos = np.zeros((1, ngeom, 3))
    geom_xmat = np.broadcast_to(np.eye(3), (1, ngeom, 3, 3)).copy()
    grown = dataclasses.replace(scene, tile_aabb=np.broadcast_to(scene.mesh_aabb[0], scene.tile_aabb.shape).copy(),
                                key=('grown', 1))
    ray_pnt = rng.uniform(-.05, .05, (1, 20, 3))
    ray_vec = unit(rng.normal(size=(1, 20, 3)))
    bounds = reference.mesh_bounds(grown, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((1, 20), MISS),
                                   np.ones((1, 20), bool))
    ninst = len(scene.tile_instance)
    assert len(bounds.env) == 20 * ninst and np.all(bounds.entry == 0)
    np.testing.assert_array_equal(bounds.ray, np.repeat(np.arange(20), ninst))
    np.testing.assert_array_equal(bounds.tile, np.tile(np.arange(ninst), 20))


@pytest.mark.parametrize('budget', [1, 7, 1 << 20])
def test_chunked_evaluation_gives_the_same_rows(monkeypatch, budget):
    """Rays in chunks of ``_BUDGET`` and level 2 in chunks of ``_BUDGET`` pairs give the dense formula's rows."""
    monkeypatch.setattr(reference, '_BUDGET', budget)
    m, scene, *arrays, valid = batch('two', nenv=2, nray=90, seed=21)
    got = reference.mesh_bounds(scene, *arrays, valid)
    want = formula_rows(scene, *arrays, valid)
    assert len(want.env)
    assert_same_rows(got, want)


# Local rays


@pytest.mark.parametrize('name', ['one', 'two'])
def test_local_rays_match_direct_transform(name):
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch(name)
    bounds = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    assert len(bounds.env)
    local_pnt, local_vec = direct_local(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec)
    instance = np.asarray(scene.tile_instance)[bounds.tile]
    np.testing.assert_allclose(bounds.local_pnt, local_pnt[bounds.env, bounds.ray, instance], rtol=1e-12,
                               atol=1e-12)
    np.testing.assert_allclose(bounds.local_vec, local_vec[bounds.env, bounds.ray, instance], rtol=1e-12,
                               atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(bounds.local_vec, axis=-1), 1., rtol=1e-12)


def test_flat_and_square_rotations_agree():
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('two')
    square = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    flat = reference.mesh_bounds(scene, geom_xpos, geom_xmat.reshape(*geom_xmat.shape[:2], 9), ray_pnt, ray_vec,
                                 t_max, valid)
    assert_same_rows(square, flat)


# Conservative candidates


@pytest.mark.parametrize('name,seed', [('one', 0), ('one', 1), ('two', 2), ('two', 3)])
def test_every_hit_face_keeps_its_tile(name, seed):
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch(name, nray=400, seed=seed)
    bounds, mask, entry = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    local_pnt, local_vec = direct_local(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec)
    hits = check_conservative(m, scene, bounds, local_pnt, local_vec, t_max, valid)
    assert hits > 200
    # The bounds prune: not every (ray, tile) pair is a candidate.
    assert mask.any() and not mask[valid].all()
    assert np.all(bounds.entry >= 0) and np.all(bounds.entry < t_max[bounds.env, bounds.ray])


def test_random_directions_from_inside_and_outside():
    rng = np.random.default_rng(7)
    mjm, m, scene = build('two')
    geom_xpos, geom_xmat = poses(mjm, 2, rng)
    ray_pnt = rng.uniform(-3, 3, (2, 500, 3)) + np.array([0., 0., .5])
    ray_vec = unit(rng.normal(size=(2, 500, 3)))
    t_max = np.full((2, 500), MISS)
    valid = np.ones((2, 500), bool)
    bounds = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    local_pnt, local_vec = direct_local(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec)
    assert check_conservative(m, scene, bounds, local_pnt, local_vec, t_max, valid) > 20
    assert_same_rows(bounds, formula_rows(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid))


def test_tiles_are_entered_after_the_mesh_box():
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('two', nray=300, seed=4)
    bounds = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    assert len(bounds.env)
    box = np.asarray(scene.mesh_aabb)[np.asarray(scene.tile_instance)[bounds.tile]]
    with np.errstate(divide='ignore', invalid='ignore'):
        inverse = 1 / bounds.local_vec
        t0 = (box[:, 0] - bounds.local_pnt) * inverse
        t1 = (box[:, 1] - bounds.local_pnt) * inverse
    mesh_entry = np.maximum(np.minimum(t0, t1).max(axis=-1), 0)
    assert np.all(bounds.entry >= mesh_entry - 1e-9)


# Rays that cannot reach a tile


def test_rays_pointing_away_have_no_rows():
    rng = np.random.default_rng(5)
    mjm, m, scene = build('one')
    geom_xpos, geom_xmat = poses(mjm, 2, rng)
    centre = geom_xpos[:, scene.mesh_geoms[0]][:, None]
    outward = unit(rng.normal(size=(2, 200, 3)))
    ray_pnt, ray_vec = centre + 5 * outward, outward
    toward, toward_mask, _ = run(scene, geom_xpos, geom_xmat, ray_pnt, -ray_vec, np.full((2, 200), MISS),
                                 np.ones((2, 200), bool))
    away = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((2, 200), MISS),
                                 np.ones((2, 200), bool))
    assert toward_mask.any(axis=-1).all()
    assert len(away.env) == 0 and away.local_pnt.shape == (0, 3)


def test_rays_beyond_t_max_have_no_rows():
    rng = np.random.default_rng(6)
    mjm, m, scene = build('one')
    geom_xpos, geom_xmat = poses(mjm, 1, rng)
    ray_pnt, ray_vec = aimed(rng, scene, geom_xpos, 200, radius=5., spread=.1)
    valid = np.ones((1, 200), bool)
    reach, reach_mask, reach_entry = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((1, 200), 10.), valid)
    short = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((1, 200), 2.), valid)
    assert reach_mask.any(axis=-1).all()
    assert len(short.env) == 0
    # A tile entered at distance e is kept for t_max just above e and dropped for t_max = e.
    entry = np.where(reach_mask, reach_entry, np.inf).min(axis=-1)
    _, above, _ = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, entry + 1e-6, valid)
    _, at, _ = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, entry, valid)
    assert above.any(axis=-1).all()
    first = reach_mask & (reach_entry == entry[..., None])
    assert not np.any(at & first)
    # The first row of every ray is its nearest tile.
    lane = reach.ray
    head = np.r_[True, lane[1:] != lane[:-1]]
    np.testing.assert_array_equal(reach.entry[head], entry[0])


def test_origins_inside_enter_at_zero_and_t_max_zero_keeps_nothing():
    """Rays that start on a face start inside its tile box: kept with entry 0 for any direction, unless t_max is 0."""
    rng = np.random.default_rng(8)
    mjm, m, scene = build('one')
    geom_xpos, geom_xmat = poses(mjm, 1, rng)
    table = scene.tile_table[0]
    face = int(scene.tile_face[table, 0])
    geom = scene.mesh_geoms[0]
    centroid = np.asarray(scene.corner_vertex[face], np.float64).mean(axis=0)
    world = geom_xpos[0, geom] + geom_xmat[0, geom] @ centroid
    ray_pnt = np.broadcast_to(world, (1, 50, 3)).copy()
    ray_vec = unit(rng.normal(size=(1, 50, 3)))
    valid = np.ones((1, 50), bool)
    _, mask, entry = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((1, 50), 1e-3), valid)
    assert mask[0, :, 0].all()
    np.testing.assert_array_equal(entry[0, :, 0], 0)
    zero = reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.zeros((1, 50)), valid)
    assert len(zero.env) == 0


# Axis-parallel directions


def test_axis_parallel_directions():
    _, m, scene = build('one')
    ngeom = len(scene.geom_type)
    geom_xpos = np.zeros((1, ngeom, 3))
    geom_xmat = np.broadcast_to(np.eye(3), (1, ngeom, 3, 3)).copy()
    low, high = scene.mesh_aabb[0]
    mid = (low + high) / 2
    rays = [
        # (origin, direction, mesh box entered, distance to the mesh box)
        ((low[0] - 1, mid[1], mid[2]), (1., 0., 0.), True, 1.),
        ((low[0] - 1, mid[1], mid[2]), (1., -0., -0.), True, 1.),
        ((mid[0], mid[1], high[2] + 1), (0., 0., -1.), True, 1.),
        ((mid[0], high[1] + 1, mid[2]), (0., -1., 0.), True, 1.),
        ((low[0] - 1, high[1] + .1, mid[2]), (1., 0., 0.), False, None),
        ((low[0] - 1, mid[1], mid[2]), (-1., 0., 0.), False, None),
        ((mid[0], mid[1], low[2] - .1), (0., 1., 0.), False, None),
    ]
    ray_pnt = np.array([[origin for origin, *_ in rays]])
    ray_vec = np.array([[direction for _, direction, *_ in rays]])
    nray = len(rays)
    t_max, valid = np.full((1, nray), MISS), np.ones((1, nray), bool)
    bounds, mask, entry = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    assert np.all(np.isfinite(bounds.entry))
    for index, (_, _, entered, distance) in enumerate(rays):
        if entered:
            assert mask[0, index].any(), index
            assert np.all(entry[0, index][mask[0, index]] >= distance - 1e-9)
        else:
            assert not mask[0, index].any(), index
    np.testing.assert_array_equal(mask[0, 0], mask[0, 1])
    np.testing.assert_array_equal(entry[0, 0], entry[0, 1])
    assert_same_rows(bounds, formula_rows(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid))
    local_pnt, local_vec = direct_local(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec)
    assert check_conservative(m, scene, bounds, local_pnt, local_vec, t_max, valid) >= 4


def test_rotated_geom_sees_the_same_local_ray():
    """The same local ray placed in the frame of each of two geoms sharing a mesh gives the same tiles."""
    rng = np.random.default_rng(9)
    mjm, m, scene = build('two')
    geom_xpos, geom_xmat = poses(mjm, 1, rng)
    local_pnt = 3 * unit(rng.normal(size=(100, 3)))
    local_vec = unit(rng.uniform(-.5, .5, (100, 3)) - local_pnt)
    masks = []
    for k, geom in enumerate(scene.mesh_geoms):
        matrix, centre = geom_xmat[0, geom], geom_xpos[0, geom]
        ray_pnt = (centre + local_pnt @ matrix.T)[None]
        ray_vec = (local_vec @ matrix.T)[None]
        bounds, mask, _ = run(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, np.full((1, 100), MISS),
                              np.ones((1, 100), bool))
        mine = np.asarray(scene.tile_instance)[bounds.tile] == k
        np.testing.assert_allclose(bounds.local_pnt[mine], local_pnt[bounds.ray[mine]], atol=1e-12)
        tiles = slice(scene.instance_start[k], scene.instance_start[k + 1])
        masks.append(mask[0, :, tiles])
    assert masks[0].any()
    np.testing.assert_array_equal(masks[0], masks[1])


# Shapes, dtypes and input checks


@pytest.mark.parametrize('nenv,nray', [(2, 5), (0, 3), (2, 0)])
def test_scene_without_meshes(nenv, nray):
    _, m, scene = build('none')
    ngeom = len(scene.geom_type)
    bounds = reference.mesh_bounds(scene, np.zeros((nenv, ngeom, 3), np.float32),
                                   np.zeros((nenv, ngeom, 3, 3), np.float32), np.zeros((nenv, nray, 3), np.float32),
                                   np.zeros((nenv, nray, 3), np.float32), np.zeros((nenv, nray), np.float32),
                                   np.ones((nenv, nray), bool))
    assert bounds.env.shape == bounds.ray.shape == bounds.tile.shape == bounds.entry.shape == (0,)
    assert bounds.local_pnt.shape == bounds.local_vec.shape == (0, 3)
    assert bounds.env.dtype == np.int32 and bounds.entry.dtype == bounds.local_pnt.dtype == np.float32


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dtype_follows_inputs_and_invalid_lanes_have_no_rows(dtype):
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('two')
    ray_pnt = ray_pnt.copy()
    ray_pnt[~valid] = np.nan
    arrays = [np.asarray(array, dtype) for array in (geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max)]
    bounds = reference.mesh_bounds(scene, *arrays, valid)
    assert bounds.local_pnt.dtype == bounds.local_vec.dtype == bounds.entry.dtype == dtype
    assert len(bounds.env) and np.all(valid[bounds.env, bounds.ray])
    assert np.all(np.isfinite(bounds.local_pnt)) and np.all(np.isfinite(bounds.entry))
    nothing = reference.mesh_bounds(scene, *arrays, np.zeros_like(valid))
    assert len(nothing.env) == 0 and nothing.entry.dtype == dtype


def test_rejects_bad_inputs():
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('one', nray=4)
    good = dict(geom_xpos=geom_xpos, geom_xmat=geom_xmat, ray_pnt=ray_pnt, ray_vec=ray_vec, t_max=t_max, valid=valid)
    cases = [
        ('valid', valid.astype(int), TypeError),
        ('valid', valid[0], ValueError),
        ('ray_pnt', ray_pnt.astype(int), TypeError),
        ('ray_pnt', ray_pnt[:, :2], ValueError),
        ('ray_vec', ray_vec.astype(np.float16), TypeError),
        ('t_max', t_max[..., None], ValueError),
        ('geom_xpos', geom_xpos[..., :2], ValueError),  # the 'one' scene has a single geom: cut the xyz axis
        ('geom_xmat', geom_xmat[..., :2], ValueError),
    ]
    for name, value, error in cases:
        with pytest.raises(error):
            reference.mesh_bounds(scene, **{**good, name: value})
    with pytest.raises(TypeError):
        reference.mesh_bounds(object(), **good)


# Kernel (NKI simulator)


def _within(scene, arrays, valid, step):
    """Dense reference mask in float64 with every box grown by ``step`` (shrunk for a negative step) and t_max
    moved alike."""
    geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max = (np.asarray(array, np.float64) for array in arrays)
    grow = np.array([-step, step])[None, :, None]
    moved = dataclasses.replace(scene, mesh_aabb=np.asarray(scene.mesh_aabb, np.float64) + grow,
                                tile_aabb=np.asarray(scene.tile_aabb, np.float64) + grow)
    limit = np.where(t_max < MISS, t_max + step * (1 + np.abs(t_max)), t_max)
    return run(moved, geom_xpos, geom_xmat, ray_pnt, ray_vec, limit, valid)[1]


def assert_kernel_rows(scene, result, expected, arrays, valid, agree=.99):
    """Kernel rows against reference rows: sorted, float32, masks equal away from slab boundaries (1e-5),
    entries and local rays close on the rows both have."""
    nenv, nray = valid.shape
    ninst = len(scene.tile_instance)
    assert result.entry.dtype == result.local_pnt.dtype == np.float32 and result.env.dtype == np.int32
    order = np.lexsort((result.tile, result.entry, result.ray, result.env))
    np.testing.assert_array_equal(order, np.arange(len(order)))
    assert np.all(valid[result.env, result.ray])
    got_mask, got_entry = dense(result, nenv, nray, ninst)
    want_mask, want_entry = dense(expected, nenv, nray, ninst)
    inner, outer = _within(scene, arrays, valid, -1e-5), _within(scene, arrays, valid, 1e-5)
    assert np.all(got_mask[inner]) and not np.any(got_mask[~outer])
    assert np.mean(got_mask == want_mask) > agree
    both = got_mask & want_mask
    assert both.any()
    np.testing.assert_allclose(got_entry[both], want_entry[both], rtol=1e-4, atol=1e-5)
    index = {key: row for row, key in enumerate(zip(expected.env, expected.ray, expected.tile, strict=False))}
    common = [(row, index[key]) for row, key in enumerate(zip(result.env, result.ray, result.tile, strict=False))
              if key in index]
    mine, theirs = (np.array(side, dtype=np.int64) for side in zip(*common, strict=True))
    np.testing.assert_allclose(result.local_pnt[mine], expected.local_pnt[theirs], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(result.local_vec[mine], expected.local_vec[theirs], rtol=1e-5, atol=1e-5)


@pytest.mark.simulator
@pytest.mark.parametrize('name,nenv,nray', [('one', 1, 37), ('two', 2, 200), ('two', 3, 128)])
def test_kernel_matches_reference(name, nenv, nray):
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch(name, nenv=nenv, nray=nray, seed=nray)
    arrays = tuple(np.asarray(array, np.float32) for array in (geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max))
    result = kernel.mesh_bounds(scene, *arrays, valid)
    expected = reference.mesh_bounds(scene, *arrays, valid)
    assert_kernel_rows(scene, result, expected, arrays, valid)


@pytest.mark.simulator
def test_kernel_axis_parallel_and_several_launches(monkeypatch):
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    monkeypatch.setattr(kernel, '_LARGEST_G', 1)
    _, m, scene = build('one')
    ngeom = len(scene.geom_type)
    low, high = np.asarray(scene.mesh_aabb[0], np.float64)
    mid = (low + high) / 2
    nray = 300
    rng = np.random.default_rng(11)
    ray_pnt = np.tile(np.array([low[0] - 1, mid[1], mid[2]]), (1, nray, 1))
    ray_pnt[0, :, 1:] += rng.uniform(-.3, .3, (nray, 2))
    ray_vec = np.tile(np.array([1., 0., 0.]), (1, nray, 1))
    arrays = (np.zeros((1, ngeom, 3), np.float32), np.broadcast_to(np.eye(3), (1, ngeom, 3, 3)).astype(np.float32),
              ray_pnt.astype(np.float32), ray_vec.astype(np.float32), np.full((1, nray), MISS, np.float32))
    valid = np.ones((1, nray), bool)
    result = kernel.mesh_bounds(scene, *arrays, valid)
    expected = reference.mesh_bounds(scene, *arrays, valid)
    assert np.all(np.isfinite(result.entry))
    assert_kernel_rows(scene, result, expected, arrays, valid, agree=0.)


@pytest.mark.simulator
def test_kernel_empty_batches_and_no_meshes():
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    for name, nenv, nray in (('none', 2, 5), ('one', 2, 0), ('one', 0, 4)):
        _, m, scene = build(name)
        ngeom = len(scene.geom_type)
        result = kernel.mesh_bounds(scene, np.zeros((nenv, ngeom, 3), np.float32),
                                    np.zeros((nenv, ngeom, 3, 3), np.float32), np.zeros((nenv, nray, 3), np.float32),
                                    np.zeros((nenv, nray, 3), np.float32), np.zeros((nenv, nray), np.float32),
                                    np.ones((nenv, nray), bool))
        assert result.env.shape == (0,) and result.local_pnt.shape == (0, 3)
        assert result.entry.dtype == np.float32
    with pytest.raises(ValueError):
        kernel.build(build('none')[2])


@pytest.mark.simulator
def test_kernel_rejects_float64_and_caches_builds():
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('one', nray=4)
    with pytest.raises(TypeError):
        kernel.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
    leaf = kernel.build(scene, 2)
    assert leaf is kernel.build(scene, 2)
    assert kernel.build(scene, 1) is not leaf
    assert leaf.reads == BINDING.reads and leaf.output_names == ('local_pnt', 'local_vec', 'tile_mask', 'tile_entry')
    with pytest.raises(ValueError):
        kernel.build(scene, 0)


@pytest.mark.simulator
def test_kernel_tile_chunks_match_reference(monkeypatch):
    """Chunks of two instance tiles, some splitting an instance, give the same candidates as one kernel."""
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    monkeypatch.setattr(kernel, '_CHUNK', 2)
    m, scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid = batch('two', nenv=2, nray=150, seed=17)
    assert len(scene.tile_instance) > 2
    arrays = tuple(np.asarray(array, np.float32) for array in (geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max))
    result = kernel.mesh_bounds(scene, *arrays, valid)
    expected = reference.mesh_bounds(scene, *arrays, valid)
    assert_kernel_rows(scene, result, expected, arrays, valid)


@pytest.mark.simulator
def test_kernel_handles_more_tiles_than_one_kernel_holds():
    """A scene with thousands of instance tiles runs in chunks instead of raising CapacityError."""
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    _, m, scene = build('one')
    ninst = 3 * kernel._CHUNK + 5
    rng = np.random.default_rng(23)
    low = rng.uniform(-1, .5, (ninst, 3))
    boxes = np.stack((low, low + rng.uniform(.05, .5, (ninst, 3))), axis=1)
    large = dataclasses.replace(scene, instance_start=np.array([0, ninst], np.int32),
                                tile_instance=np.zeros(ninst, np.int32), tile_table=np.zeros(ninst, np.int32),
                                tile_aabb=boxes, mesh_aabb=np.array([[[-1., -1., -1.], [1., 1., 1.]]]),
                                key=('many tiles', ninst))
    ngeom = len(scene.geom_type)
    nray = 40
    ray_pnt = rng.uniform(-3, 3, (1, nray, 3))
    ray_vec = unit(-ray_pnt + rng.uniform(-.5, .5, (1, nray, 3)))
    arrays = (np.zeros((1, ngeom, 3), np.float32), np.broadcast_to(np.eye(3), (1, ngeom, 3, 3)).astype(np.float32),
              ray_pnt.astype(np.float32), ray_vec.astype(np.float32), np.full((1, nray), MISS, np.float32))
    valid = np.ones((1, nray), bool)
    result = kernel.mesh_bounds(large, *arrays, valid)
    assert len(result.env) and result.tile.max() >= 2 * kernel._CHUNK
    expected = reference.mesh_bounds(large, *arrays, valid)
    assert_kernel_rows(large, result, expected, arrays, valid)


@pytest.mark.simulator
def test_kernel_capacity_error_names_the_tile_count():
    from neuron_sim.runtime import conv
    from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel

    _, m, scene = build('one')
    ninst = 20000
    large = dataclasses.replace(scene, instance_start=np.array([0, ninst], np.int32),
                                tile_instance=np.zeros(ninst, np.int32), tile_table=np.zeros(ninst, np.int32),
                                tile_aabb=np.zeros((ninst, 2, 3)))
    with pytest.raises(conv.CapacityError, match=f'{ninst} mesh tiles'):
        kernel.build(large, 1)
