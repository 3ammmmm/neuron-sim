"""Candidate triangle hits of (ray, mesh tile) rows: nearest distance and face against the raw-face mesh ray,
barycentric weights, the distance limit, padding slots, the tie rule, invalid and empty input, argument checks,
then the kernel against the reference in the NKI simulator, with a table input and with a constant table.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.primitives.ray_mesh.reference import ray_mesh, ray_triangle
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.primitives.vector_math import reference as vector_math
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, TILE
from neuron_sim.render.pathtrace.pathtrace_triangle_hit import reference
from neuron_sim.render.pathtrace.pathtrace_triangle_hit.static import BINDING, TriangleHit
from neuron_sim.types import Model, Option

GRID = 10


def octahedron():
    """Vertices and outward faces of the unit octahedron (8 faces)."""
    vertices = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                      [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    return vertices, faces


def wavy_grid(cells=GRID):
    """A curved open grid over [-1, 1]^2 with ``2 cells^2`` faces (200 for the default: two tiles)."""
    axis = np.linspace(-1., 1., cells + 1)
    x, y = np.meshgrid(axis, axis, indexing='ij')
    z = 0.15 * np.sin(2. * x) * np.cos(3. * y)
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    faces = []
    for i in range(cells):
        for j in range(cells):
            a = i * (cells + 1) + j
            b = a + cells + 1
            faces += [(a, b, b + 1), (a, b + 1, a + 1)]
    return vertices, np.array(faces)


def mesh_model(*meshes, dtype=np.float64):
    """An inline raw-mesh model: the given (vertices, faces) meshes, in order."""
    vertadr, faceadr, nvert, nface = [], [], 0, 0
    for vertices, faces in meshes:
        vertadr.append(nvert)
        faceadr.append(nface)
        nvert += len(vertices)
        nface += len(faces)
    arrays = {'mesh_vert': np.concatenate([vertices for vertices, _ in meshes]).astype(dtype),
              'mesh_face': np.concatenate([faces for _, faces in meshes]).astype(np.int32),
              'mesh_vertadr': np.array(vertadr), 'mesh_faceadr': np.array(faceadr)}
    return Model(Option(), {'nmesh': len(meshes), 'nmeshface': nface, 'nmeshvert': nvert}, arrays, {}, dtype)


def corners(m, mesh):
    """Local corner positions (F, 3, 3) of the faces of ``mesh``."""
    start = int(m.mesh_faceadr[mesh])
    stop = int(m.mesh_faceadr[mesh + 1]) if mesh + 1 < m.nmesh else int(m.nmeshface)
    return np.asarray(m.mesh_vert)[int(m.mesh_vertadr[mesh]) + np.asarray(m.mesh_face)[start:stop]]


def tile_tables(m, seed=0):
    """Scene-like tile tables built independently of the scene builder.

    Every mesh's faces are shuffled, cut into runs of ``TILE`` and padded with zero columns and face -1. Returns the
    scene stand-in (``tile_coef``, ``tile_face``) and, per mesh, the list of its table indices.
    """
    rng = np.random.default_rng(seed)
    coefs, faces, tables = [], [], []
    for mesh in range(m.nmesh):
        coef = np.asarray(mesh_coef(m, mesh)).reshape(10, -1, 5)
        count = coef.shape[1]
        ntile = -(-count // TILE)
        slots = np.full(ntile * TILE, -1)
        slots[:count] = rng.permutation(count)
        tables.append(list(range(len(coefs), len(coefs) + ntile)))
        for tile in slots.reshape(ntile, TILE):
            real = tile >= 0
            block = np.zeros((10, TILE, 5), dtype=coef.dtype)
            block[:, real] = coef[:, tile[real]]
            coefs.append(block.reshape(10, 5 * TILE))
            faces.append(np.where(real, int(m.mesh_faceadr[mesh]) + tile, -1))
    scene = SimpleNamespace(tile_coef=np.stack(coefs), tile_face=np.stack(faces).astype(np.int32))
    return scene, tables


def aimed_rays(n, seed, dtype=np.float64):
    """Unit rays from a sphere of radius 2.5 towards random points of [-0.8, 0.8]^3 (most hit, some miss)."""
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(n, 3))
    start = 2.5 * start / np.linalg.norm(start, axis=1, keepdims=True)
    vec = rng.uniform(-0.8, 0.8, size=(n, 3)) - start
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return start.astype(dtype), vec.astype(dtype)


def candidate_rows(pnt, vec, tables):
    """One row per (ray, table): rays repeated, tables tiled. Returns (table, pnt, vec)."""
    count = len(tables)
    return (np.tile(np.asarray(tables, dtype=np.int32), len(pnt)), np.repeat(pnt, count, axis=0),
            np.repeat(vec, count, axis=0))


def run(scene, table, pnt, vec, t_max=None, valid=None, entry=reference.triangle_hit):
    n = len(table)
    t_max = np.full(n, MISS, dtype=pnt.dtype) if t_max is None else t_max
    valid = np.ones(n, dtype=bool) if valid is None else valid
    return entry(scene, table, pnt, vec, t_max, valid)


def per_ray(hit, count):
    """The nearest row of each ray over its ``count`` consecutive rows: (t, face)."""
    t = hit.t.reshape(-1, count)
    pick = np.argmin(t, axis=1)
    lanes = np.arange(len(t))
    return t[lanes, pick], hit.face.reshape(-1, count)[lanes, pick]


def brute_faces(m, mesh, pnt, vec):
    """Distances (n, F) of every ray to every face of ``mesh`` by the projected triangle test."""
    tri = corners(m, mesh)
    basis = np.stack(vector_math.orthogonals(vector_math.normalize(vec)), axis=-1)
    return ray_triangle(tri[:, 0], tri[:, 1], tri[:, 2], pnt[:, None], vec[:, None], basis[:, None])


def test_binding_and_result():
    assert BINDING.reads == ('table', 'local_pnt', 'local_vec', 't_max')
    assert BINDING.writes == ('t', 'face', 'bary')
    assert TriangleHit._fields == ('t', 'face', 'bary')


@pytest.mark.parametrize('mesh', [0, 1])
def test_nearest_matches_mesh_ray(mesh):
    """Every ray against every tile of the mesh: the nearest row equals the raw-face mesh ray and the face found by
    testing each face on its own."""
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m, seed=mesh)
    assert len(tables[1]) == 2 and scene.tile_face[tables[1][-1]].min() == -1
    pnt, vec = aimed_rays(400, seed=10 + mesh)
    table, rows_pnt, rows_vec = candidate_rows(pnt, vec, tables[mesh])
    hit = run(scene, table, rows_pnt, rows_vec)
    assert hit.t.dtype == np.float64 and hit.face.dtype == np.int32 and hit.bary.shape == (len(table), 2)
    t, face = per_ray(hit, len(tables[mesh]))
    want = ray_mesh(m, mesh, pnt, vec)
    found = np.isfinite(want)
    assert 50 < found.sum() < len(pnt)
    np.testing.assert_array_equal(t < MISS, found)
    np.testing.assert_allclose(t[found], want[found], rtol=1e-9, atol=1e-12)
    assert np.all(face[~found] == -1)
    dist = brute_faces(m, mesh, pnt, vec)
    ordered = np.sort(dist, axis=1)
    unique = found & (ordered[:, 1] - ordered[:, 0] > 1e-9)
    assert unique.sum() > 40
    want_face = int(m.mesh_faceadr[mesh]) + np.argmin(dist, axis=1)
    np.testing.assert_array_equal(face[unique], want_face[unique])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bary_rebuild_the_hit_point(dtype):
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m, seed=3)
    pnt, vec = aimed_rays(300, seed=4, dtype=dtype)
    table, rows_pnt, rows_vec = candidate_rows(pnt, vec, tables[0] + tables[1])
    hit = run(scene, table, rows_pnt, rows_vec)
    assert hit.t.dtype == dtype and hit.bary.dtype == dtype
    found = hit.face >= 0
    assert found.sum() > 100
    if dtype == np.float32:
        found &= cosine(m, hit, rows_vec) >= 0.05
    tri = np.concatenate([corners(m, mesh) for mesh in range(m.nmesh)])[hit.face[found]]
    b1, b2 = hit.bary[found, 0].astype(np.float64), hit.bary[found, 1].astype(np.float64)
    point = (1 - b1 - b2)[:, None] * tri[:, 0] + b1[:, None] * tri[:, 1] + b2[:, None] * tri[:, 2]
    along = rows_pnt[found].astype(np.float64) + hit.t[found, None] * rows_vec[found].astype(np.float64)
    atol = 1e-3 if dtype == np.float32 else 1e-9
    np.testing.assert_allclose(point, along, atol=atol)
    corner = np.stack((1 - b1 - b2, b1, b2), axis=1)
    assert np.all(corner >= -atol) and np.all(corner <= 1 + atol)
    missed = hit.face < 0
    assert np.all(hit.bary[missed] == 0) and np.all(hit.t[missed] == np.asarray(MISS, dtype=dtype))


def test_t_max_is_exclusive():
    m = mesh_model(octahedron())
    scene, tables = tile_tables(m)
    pnt, vec = aimed_rays(200, seed=5)
    table, pnt, vec = candidate_rows(pnt, vec, tables[0])
    free = run(scene, table, pnt, vec)
    found = free.face >= 0
    assert found.sum() > 50
    for t_max, hits in ((0.5 * free.t, False), (free.t, False), (np.nextafter(free.t, np.inf), True),
                        (np.full_like(free.t, 100.), True)):
        hit = run(scene, table, pnt, vec, t_max=np.where(found, t_max, 100.))
        if hits:
            np.testing.assert_array_equal(hit.face, free.face)
            np.testing.assert_array_equal(hit.t, free.t)
            np.testing.assert_array_equal(hit.bary, free.bary)
        else:
            assert np.all(hit.face[found] == -1) and np.all(hit.t[found] == MISS)
    hit = run(scene, table, pnt, vec, t_max=np.zeros(len(table)))
    assert np.all(hit.face == -1)


def fill_padding(scene):
    """The tables with every padding slot holding a face of an octahedron twice as large (face index still -1).

    Rays from outside reach the large octahedron first, so a padding slot that took part would win.
    """
    vertices, faces = octahedron()
    large = np.asarray(mesh_coef(mesh_model((2. * vertices, faces)), 0)).reshape(10, -1, 5)
    coef = np.asarray(scene.tile_coef).reshape(len(scene.tile_coef), 10, -1, 5).copy()
    for index, tile_face in enumerate(scene.tile_face):
        padding = np.flatnonzero(tile_face < 0)
        coef[index][:, padding] = large[:, np.arange(len(padding)) % large.shape[1]]
    return SimpleNamespace(tile_coef=coef.reshape(np.shape(scene.tile_coef)), tile_face=scene.tile_face)


def test_padding_never_hits():
    """Padding slots that hold nearer faces still never hit."""
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m, seed=8)
    filled = fill_padding(scene)
    assert filled.tile_coef[0].any() and not scene.tile_coef[0, :, 5 * 8:].any()
    pnt, vec = aimed_rays(200, seed=6)
    table, pnt, vec = candidate_rows(pnt, vec, tables[0] + tables[1])
    want = run(scene, table, pnt, vec)
    assert (want.face >= 0).sum() > 50
    got = run(filled, table, pnt, vec)
    for name in TriangleHit._fields:
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name))


def test_equal_distance_goes_to_the_smaller_slot():
    m = mesh_model(octahedron())
    coef = np.asarray(mesh_coef(m, 0)).reshape(10, 8, 5)
    tile = np.zeros((10, TILE, 5))
    faces = np.full(TILE, -1, dtype=np.int32)
    tile[:, 7], faces[7] = coef[:, 0], 50
    tile[:, 3], faces[3] = coef[:, 0], 90
    scene = SimpleNamespace(tile_coef=tile.reshape(1, 10, 5 * TILE), tile_face=faces[None])
    pnt = np.array([[0.2, 0.2, 2.]])
    vec = np.array([[0., 0., -1.]])
    hit = run(scene, np.zeros(1, dtype=np.int32), pnt, vec)
    assert hit.face[0] == 90
    np.testing.assert_allclose(hit.t[0], 2. - 0.6)


def test_invalid_rows_and_empty_input():
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m)
    pnt, vec = aimed_rays(60, seed=7)
    table, pnt, vec = candidate_rows(pnt, vec, tables[0])
    valid = np.arange(len(table)) % 3 != 0
    junk = np.where(valid, table, 10_000).astype(np.int32)
    hit = run(scene, junk, pnt, vec, valid=valid)
    full = run(scene, table, pnt, vec)
    assert np.all(hit.t[~valid] == MISS) and np.all(hit.face[~valid] == -1) and np.all(hit.bary[~valid] == 0)
    np.testing.assert_array_equal(hit.face[valid], full.face[valid])
    np.testing.assert_array_equal(hit.t[valid], full.t[valid])
    empty = run(scene, np.zeros(0, np.int32), np.zeros((0, 3)), np.zeros((0, 3)))
    assert empty.t.shape == (0,) and empty.face.shape == (0,) and empty.bary.shape == (0, 2)
    assert empty.face.dtype == np.int32 and empty.t.dtype == np.float64
    no_tables = SimpleNamespace(tile_coef=np.zeros((0, 10, 5 * TILE)), tile_face=np.zeros((0, TILE), np.int32))
    assert run(no_tables, np.zeros(0, np.int32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)).t.size == 0


@pytest.mark.parametrize('change,error', [
    (dict(table=np.full(4, 9, np.int32)), ValueError),
    (dict(table=np.full(4, -1, np.int32)), ValueError),
    (dict(table=np.zeros(4)), TypeError),
    (dict(table=np.zeros(3, np.int32)), ValueError),
    (dict(local_pnt=np.zeros((4, 2))), ValueError),
    (dict(local_vec=np.zeros((4, 3), np.int32)), TypeError),
    (dict(t_max=np.zeros(5)), ValueError),
    (dict(valid=np.ones(4, np.int32)), TypeError),
    (dict(valid=np.ones((4, 1), bool)), ValueError),
])
def test_argument_checks(change, error):
    m = mesh_model(octahedron())
    scene, _ = tile_tables(m)
    arguments = dict(table=np.zeros(4, np.int32), local_pnt=np.zeros((4, 3)), local_vec=np.ones((4, 3)),
                     t_max=np.ones(4), valid=np.ones(4, bool))
    arguments.update(change)
    with pytest.raises(error):
        reference.triangle_hit(scene, **arguments)


def mixed_rows(seed, nray):
    """Rows of three tables of two meshes in a shuffled order, with some invalid rows."""
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m, seed=seed)
    pnt, vec = aimed_rays(nray, seed=seed, dtype=np.float32)
    table, pnt, vec = candidate_rows(pnt, vec, tables[0] + tables[1])
    order = np.random.default_rng(seed).permutation(len(table))
    table, pnt, vec = table[order], pnt[order], vec[order]
    valid = np.random.default_rng(seed + 1).random(len(table)) > 0.1
    t_max = np.where(np.arange(len(table)) % 7 == 0, np.float32(2.), np.float32(MISS)).astype(np.float32)
    return m, scene, table, pnt, vec, t_max, valid


def weights(hit):
    """Barycentric weights of all three corners, (n, 3)."""
    return np.concatenate((1 - hit.bary.sum(axis=1, keepdims=True), hit.bary), axis=1)


def cosine(m, hit, vec):
    """|cos| between each ray and the geometric normal of its face (0 on a miss)."""
    tri = np.concatenate([corners(m, mesh) for mesh in range(m.nmesh)])[np.maximum(hit.face, 0)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.where(hit.face >= 0, np.abs(np.sum(normal * vec, axis=1)), 0.)


def ambiguous(m, hit, vec, t_max):
    """Hits where float32 rounding may decide the outcome: near an edge, at grazing angles or at the limit."""
    return ((weights(hit).min(axis=1) <= 1e-3) | (cosine(m, hit, vec) < 0.05)
            | (np.abs(hit.t - t_max) <= 1e-3 * np.abs(t_max)))


def assert_kernel_matches(m, got, want, vec, t_max):
    """Faces equal and distances and weights close on clear hits; no other difference except ambiguous hits."""
    assert got.t.dtype == np.float32 and got.bary.dtype == np.float32 and got.face.dtype == np.int32
    clear = (want.face >= 0) & ~ambiguous(m, want, vec, t_max)
    assert clear.sum() > 50
    np.testing.assert_array_equal(got.face[clear], want.face[clear])
    np.testing.assert_allclose(got.t[clear], want.t[clear], rtol=1e-4)
    np.testing.assert_allclose(got.bary[clear], want.bary[clear], atol=1e-3)
    missed = want.face < 0
    assert np.all((got.face[missed] == -1) | ambiguous(m, got, vec, t_max)[missed])
    assert np.all(got.t[got.face < 0] == MISS) and np.all(got.bary[got.face < 0] == 0)


@pytest.mark.simulator
@pytest.mark.parametrize('seed,nray', [(11, 60), (12, 130)])
def test_kernel_matches_reference(seed, nray):
    """Rows of several tables mixed, counts that are not a multiple of 128, invalid rows and finite limits."""
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    m, scene, table, pnt, vec, t_max, valid = mixed_rows(seed, nray)
    assert len(table) % 128
    want = reference.triangle_hit(scene, table, pnt, vec, t_max, valid)
    got = kernel.triangle_hit(scene, table, pnt, vec, t_max, valid)
    assert_kernel_matches(m, got, want, vec, t_max)
    assert np.all(got.face[~valid] == -1)


@pytest.mark.simulator
def test_kernel_several_launches():
    """More lane groups than one launch holds, padding slots that hold nearer faces, and a single valid row."""
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    m, scene, table, pnt, vec, t_max, valid = mixed_rows(13, 64 * kernel._LARGEST_G + 1)
    assert len(kernel._groups(table.astype(np.int64), valid)) > kernel._LARGEST_G
    want = reference.triangle_hit(scene, table, pnt, vec, t_max, valid)
    assert_kernel_matches(m, kernel.triangle_hit(fill_padding(scene), table, pnt, vec, t_max, valid), want, vec,
                          t_max)
    single = np.zeros(len(table), dtype=bool)
    single[np.flatnonzero(valid & (want.face >= 0) & ~ambiguous(m, want, vec, t_max))[0]] = True
    alone = kernel.triangle_hit(scene, table, pnt, vec, t_max, single)
    assert np.all(alone.face[~single] == -1)
    np.testing.assert_array_equal(alone.face[single], want.face[single])


@pytest.mark.simulator
def test_kernel_empty_and_float32_only():
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    _, scene, table, pnt, vec, t_max, valid = mixed_rows(14, 8)
    empty = kernel.triangle_hit(scene, table, pnt, vec, t_max, np.zeros(len(table), dtype=bool))
    assert np.all(empty.face == -1) and np.all(empty.t == MISS) and empty.t.dtype == np.float32
    none = kernel.triangle_hit(scene, np.zeros(0, np.int32), np.zeros((0, 3), np.float32),
                               np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, bool))
    assert none.t.shape == (0,) and none.bary.shape == (0, 2)
    with pytest.raises(TypeError):
        kernel.triangle_hit(scene, table, pnt.astype(np.float64), vec, t_max, valid)
    with pytest.raises(TypeError):
        kernel.triangle_hit(scene, table, pnt, vec, t_max.astype(np.float64), valid)


@pytest.mark.simulator
def test_kernel_build_is_cached_and_checked():
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    leaf = kernel.build()
    assert kernel.build(1, TILE) is leaf and leaf.tile == TILE
    assert kernel.build(2).G == 2 and kernel.build(1, 8) is not leaf
    assert leaf.reads == BINDING.reads and leaf.output_names == ('nearest',)
    assert leaf.shapes[0] == (10, 1, 1, 5 * TILE) and leaf.shapes[1:] == ((128, 1, 1, 3), (128, 1, 1, 3),
                                                                           (128, 1, 1, 1))
    for G in (0, -1, 1.0, True):
        with pytest.raises(ValueError):
            kernel.build(G)
    for tile in (0, TILE + 1, 2.0, True):
        with pytest.raises(ValueError):
            kernel.build(1, tile)


def constant_rows(seed, count, index):
    """``count`` float32 rays, all of table ``index`` of an octahedron and grid scene, with some finite limits."""
    m = mesh_model(octahedron(), wavy_grid())
    scene, tables = tile_tables(m, seed=seed)
    pnt, vec = aimed_rays(count, seed=seed, dtype=np.float32)
    t_max = np.where(np.arange(count) % 5 == 0, np.float32(2.), np.float32(MISS)).astype(np.float32)
    return m, scene, tables, pnt, vec, t_max


def launch_constant(leaf, scene, index, pnt, vec, t_max):
    """Run the constant-table kernel ``leaf`` on rows ``r`` packed at lane ``r % 128`` of group ``r // 128``."""
    count = len(pnt)
    lane, group = np.arange(count) % 128, np.arange(count) // 128
    args = [np.zeros(shape, np.float32) for shape in leaf.shapes]
    args[0][lane, group, 0] = pnt
    args[1][lane, group, 0] = vec
    args[2][lane, group, 0, 0] = t_max
    outputs = leaf.simulate_batch(*args)
    nearest = outputs[0] if isinstance(outputs, tuple) else outputs
    values = np.asarray(nearest, np.float32).reshape(128, leaf.G, 5)[lane, group]
    slot = np.where(np.isfinite(values[:, 1]), np.rint(values[:, 1]), -1).astype(np.int64)
    table = np.full(count, index, np.int64)
    return reference._finish(np.asarray(scene.tile_face), table, values[:, 0] < MISS, values[:, 0], slot,
                             values[:, 2:], np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('G,count', [(1, 128), (2, 250)])
def test_kernel_constant_table_matches_reference(G, count):
    """A table compiled into the kernel with ``emit_table`` gives the result of the table input, in every group."""
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    m, scene, tables, pnt, vec, t_max = constant_rows(17, count, 0)
    index = tables[0][0]
    leaf = kernel._build_table(scene.tile_coef[index], G)
    assert leaf.G == G and leaf.tile == TILE and leaf.output_names == ('nearest',)
    assert leaf.shapes == ((128, G, 1, 3), (128, G, 1, 3), (128, G, 1, 1))
    got = launch_constant(leaf, scene, index, pnt, vec, t_max)
    table = np.full(count, index, np.int32)
    want = reference.triangle_hit(scene, table, pnt, vec, t_max, np.ones(count, bool))
    assert_kernel_matches(m, got, want, vec, t_max)
    # The table-input kernel on the same rows agrees with the constant one face for face.
    rows = kernel.triangle_hit(scene, table, pnt, vec, t_max, np.ones(count, bool))
    np.testing.assert_array_equal(rows.face, got.face)
    np.testing.assert_array_equal(rows.t, got.t)


@pytest.mark.simulator
def test_kernel_constant_table_of_a_padded_grid_tile():
    """The last grid tile has padding slots (zero columns); the constant form keeps them from hitting."""
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel

    m, scene, tables, pnt, vec, t_max = constant_rows(18, 128, 1)
    index = tables[1][-1]
    assert scene.tile_face[index].min() == -1
    got = launch_constant(kernel._build_table(scene.tile_coef[index]), scene, index, pnt, vec, t_max)
    want = reference.triangle_hit(scene, np.full(128, index, np.int32), pnt, vec, t_max, np.ones(128, bool))
    clear = (want.face >= 0) & ~ambiguous(m, want, vec, t_max)
    assert clear.sum() > 10
    np.testing.assert_array_equal(got.face[clear], want.face[clear])
    np.testing.assert_allclose(got.t[clear], want.t[clear], rtol=1e-4)
    assert np.all(np.isin(got.face[got.face >= 0], scene.tile_face[index][scene.tile_face[index] >= 0]))


@pytest.mark.simulator
def test_emit_table_ops_and_checks():
    from neuron_sim.primitives.ray_mesh.kernel import BLOCK
    from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel
    from neuron_sim.runtime import conv

    m = mesh_model(octahedron())
    scene, tables = tile_tables(m)
    coef = scene.tile_coef[tables[0][0]]
    cx = conv.Context(2)
    pnt, vec, limit = cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 1)
    dma = cx.instructions['DMA']
    table = kernel.emit_table(cx, coef)
    assert table.shape == (1, 5 * TILE) and cx.shapes[table.slot] == (128, 2, 1, 5 * TILE)
    assert cx.instructions['DMA'] == dma + 2
    name, dest, left, constant = cx.ops[-1]
    assert (name, dest, left) == ('tile_table', table.slot, None)
    assert constant.dtype == np.float32 and not constant.flags.writeable
    np.testing.assert_array_equal(constant, np.asarray(coef, np.float32))
    out = kernel.emit(cx, pnt, vec, limit, source=table.slot)
    assert out.shape == (1, 5)
    intersect = [op for op in cx.ops if op[0] == 'tile_intersect']
    assert len(intersect) == 1 and intersect[0][2][1] == table.slot and intersect[0][3] is None
    # The table stays alive for further tests against it; a released or wrong slot is refused.
    kernel.emit(cx, pnt, vec, limit, source=table.slot)
    with pytest.raises(ValueError):
        kernel.emit(cx, pnt, vec, limit, source=pnt.slot)
    with pytest.raises(ValueError):
        kernel.emit(cx, pnt, vec, limit, source=len(cx.shapes))
    with pytest.raises(ValueError):
        kernel.emit(cx, pnt, vec, limit, tile=8, source=table.slot)
    cx.release(table)
    with pytest.raises(ValueError):
        kernel.emit(cx, pnt, vec, limit, source=table.slot)
    too_wide = np.zeros((10, 5 * (BLOCK + 1)))
    for bad in (coef[:9], coef[:, :-1], too_wide, np.full_like(coef, np.nan)):
        with pytest.raises(ValueError):
            kernel.emit_table(cx, bad)
