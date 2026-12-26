"""Intersection of the path tracer: nearest hits of primitives and meshes against the first-hit ray query, culling
of meshes behind a nearer primitive, the front-to-back two-pass mesh test against a single test of every candidate
(ties included), hit points on the reported face, normals, interpolated texture coordinates, tangents of planes and
textured meshes with the texture handedness of mirrored faces, distance limits of shadow-style queries, the tile
tie rule, scenes without meshes, invalid lanes, input checks, and the kernel composition against the reference in
the NKI simulator.
"""

import dataclasses
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.ray import reference as ray_reference
from neuron_sim.render.pathtrace.pathtrace_intersect import host, reference
from neuron_sim.render.pathtrace.pathtrace_intersect.static import Hit
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import reference as bounds_reference
from neuron_sim.render.pathtrace.pathtrace_primitive_hit import reference as primitive_reference
from neuron_sim.render.pathtrace.pathtrace_scene import host as scene_host
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, TILE, PathTrace
from neuron_sim.render.pathtrace.pathtrace_triangle_hit import reference as triangle_reference
from neuron_sim.runtime import loader

CAMERA = '<camera name="eye" pos="0 -9 2" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'
DOWN = (0., 0., -1.)


def blob(lat=10, lon=14, scale=(1., .6, .4)):
    """Vertex and face strings of a closed ellipsoid mesh with outward winding: 2 lon (lat - 1) faces."""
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
    return vertices, faces


def crate(half=(.6, .4, .3)):
    """Vertices, outward faces and per-vertex texture coordinates of a box mesh; the coordinates are an affine
    function of the vertex position, so barycentric interpolation gives the same function at every surface point."""
    vertices = [(sx * half[0], sy * half[1], sz * half[2]) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    faces = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
             (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
    texcoord = [(.5 + .8 * x + .1 * z, .5 + .6 * y - .2 * z) for x, y, z in vertices]
    return vertices, faces, texcoord


def numbers(rows):
    return ' '.join(' '.join(f'{value:.9g}' for value in row) for row in rows)


BLOB_VERTEX, BLOB_FACE = blob()
CRATE_VERTEX, CRATE_FACE, CRATE_UV = crate()
ASSETS = (f'<mesh name="blob" vertex="{numbers(BLOB_VERTEX)}" face="{numbers(BLOB_FACE)}"/>'
          f'<mesh name="crate" vertex="{numbers(CRATE_VERTEX)}" face="{numbers(CRATE_FACE)}" '
          f'texcoord="{numbers(CRATE_UV)}"/>'
          '<material name="clear" rgba="1 1 1 0"/>')

SCENE = '''
  <geom name="floor" type="plane" size="6 6 .1"/>
  <geom name="ball" type="sphere" size=".5" pos="-2.5 0 1"/>
  <geom name="pill" type="capsule" size=".3 .4" pos="2.5 1 1" euler="30 0 0"/>
  <geom name="block" type="box" size=".3 .4 .5" pos="0 2.5 .5"/>
  <geom name="lump" type="mesh" mesh="blob" pos="0 0 1"/>
  <geom name="painted" type="mesh" mesh="crate" pos="-1 -2.5 .8" euler="0 0 25"/>
  <body name="free" pos="1.2 -1.8 1.2" euler="20 -35 60">
    <freejoint/>
    <geom name="turned" type="mesh" mesh="blob"/>
  </body>
  <body name="spinner" pos="-2 2 1">
    <freejoint/>
    <geom name="can" type="cylinder" size=".3 .2"/>
  </body>
'''

PRIMITIVES_ONLY = '''
  <geom name="floor" type="plane" size="6 6 .1"/>
  <geom name="ball" type="sphere" size=".5" pos="-2.5 0 1"/>
  <geom name="block" type="box" size=".3 .4 .5" pos="0 2.5 .5"/>
  <geom name="ghost" type="mesh" mesh="blob" pos="0 0 1" material="clear"/>
'''


def build(body=SCENE, nenv=1, dtype=np.float64):
    """Model, engine model, batch data and scene; environment e moves and turns every free body by e steps.

    Contact is off: the stages only read poses, and the scene pairs a cylinder with a box and meshes, which have
    no contact routine (docs/known-limits.md)."""
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco><option><flag contact="disable"/></option><asset>{ASSETS}</asset>'
        f'<worldbody>{CAMERA}{body}</worldbody></mujoco>')
    states = []
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        for address in mjm.jnt_qposadr[mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE]:
            state.qpos[address:address + 3] += (.2 * env, -.15 * env, .1 * env)
            turn = np.array([1., .1 * env, .2 * env, -.15 * env])
            state.qpos[address + 3:address + 7] = turn / np.linalg.norm(turn)
        mujoco.mj_forward(mjm, state)
        states.append(state)
    m = loader.put_model(mjm)
    d = loader.put_data(mjm, states, m, dtype)
    return mjm, m, d, scene_host.scene(m, PathTrace())


def gid(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def rays(d, pnt, vec):
    """Rays given as (nray, 3) (the same in every environment) or (nenv, nray, 3), in the data dtype."""
    dtype = d.geom_xpos.dtype
    nenv = d.geom_xpos.shape[0]
    pnt, vec = np.asarray(pnt, dtype), np.asarray(vec, dtype)
    if pnt.ndim == 2:
        pnt, vec = (np.broadcast_to(value, (nenv, *value.shape)).copy() for value in (pnt, vec))
    return pnt, vec


def trace(scene, d, pnt, vec, t_max=MISS, valid=True, entry=reference.intersect):
    pnt, vec = rays(d, pnt, vec)
    shape = pnt.shape[:2]
    t_max = np.broadcast_to(np.asarray(t_max, d.geom_xpos.dtype), shape)
    valid = np.broadcast_to(np.asarray(valid, bool), shape)
    return entry(scene, d.geom_xpos, d.geom_xmat, pnt, vec, t_max, valid)


def unit(vectors):
    vectors = np.asarray(vectors, np.float64)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def random_rays(rng, nenv, nray, radius=12.):
    """Rays from a sphere around the scene towards random points in it; one in five points anywhere."""
    direction = unit(rng.normal(size=(nenv, nray, 3)))
    origin = np.array([0., 0., 1.]) + radius * direction
    target = rng.uniform((-3.2, -3.2, -.2), (3.2, 3.2, 2.2), size=(nenv, nray, 3))
    vec = unit(target - origin)
    away = rng.random((nenv, nray)) < .2
    vec[away] = unit(rng.normal(size=(int(away.sum()), 3)))
    return origin, vec


def rotations(d):
    xpos = np.asarray(d.geom_xpos, np.float64)
    return xpos, np.asarray(d.geom_xmat, np.float64).reshape(*xpos.shape[:2], 3, 3)


def local_points(d, hit, pnt, vec):
    """Hit points (nenv, nray, 3) in the frame of the geom hit (zero for misses)."""
    xpos, xmat = rotations(d)
    geom = np.maximum(hit.geomid, 0)
    point = np.asarray(pnt, np.float64) + np.asarray(hit.t, np.float64)[..., None] * np.asarray(vec, np.float64)
    center = np.take_along_axis(xpos, geom[..., None], axis=1)
    rotation = np.take_along_axis(xmat, geom[..., None, None], axis=1)
    local = np.einsum('eri,erij->erj', point - center, rotation)
    return np.where((hit.geomid >= 0)[..., None], local, 0)


def spies(calls):
    """Reference stages that record their arguments in ``calls``: ``'bounds'`` the limit and the candidate rows,
    ``'triangles'`` a list of ``(table, t_max)`` per call."""

    def bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
        result = bounds_reference.mesh_bounds(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid)
        calls['bounds'] = (np.array(t_max), result)
        return result

    def triangles(scene, table, local_pnt, local_vec, t_max, valid):
        calls.setdefault('triangles', []).append((np.array(table), np.array(t_max)))
        return triangle_reference.triangle_hit(scene, table, local_pnt, local_vec, t_max, valid)

    return host.IntersectStages(primitive_reference.primitive_hit, bounds, triangles)


def single_pass(scene, d, pnt, vec, t_max, valid):
    """Every candidate row through the triangle test at once, nearest row per ray (ties: the smaller instance
    tile), a primitive keeping an equal distance. Returns ``(t, geomid, face)``: the oracle of the two passes."""
    xpos, xmat = d.geom_xpos, d.geom_xmat
    dtype = np.result_type(pnt, vec)
    prim = primitive_reference.primitive_hit(scene, xpos, xmat, pnt, vec, t_max, valid)
    geomid = np.where(valid, prim.geomid, -1).astype(np.int32)
    t = np.where(geomid >= 0, prim.t, MISS).astype(dtype)
    face = np.full(geomid.shape, -1, np.int32)
    limit = np.minimum(np.asarray(t_max, dtype), t)
    rows = bounds_reference.mesh_bounds(scene, xpos, xmat, pnt, vec, limit, valid)
    if not len(rows.env):
        return t, geomid, face
    env, ray, tile = (rows.env.astype(np.int64), rows.ray.astype(np.int64), rows.tile.astype(np.int64))
    hit = triangle_reference.triangle_hit(scene, np.asarray(scene.tile_table)[tile], rows.local_pnt, rows.local_vec,
                                          limit[env, ray], np.ones(len(env), bool))
    found = hit.face >= 0
    env, ray, tile, distance, hit_face = env[found], ray[found], tile[found], hit.t[found], hit.face[found]
    lane = env * valid.shape[1] + ray
    order = np.lexsort((tile, distance, lane))
    first = np.r_[True, lane[order][1:] != lane[order][:-1]] if order.size else np.zeros(0, bool)
    pick = order[first]
    env, ray, tile, distance, hit_face = env[pick], ray[pick], tile[pick], distance[pick], hit_face[pick]
    nearer = distance < t[env, ray]
    env, ray, tile = env[nearer], ray[nearer], tile[nearer]
    t[env, ray] = distance[nearer]
    geomid[env, ray] = np.asarray(scene.mesh_geoms)[np.asarray(scene.tile_instance)[tile]]
    face[env, ray] = hit_face[nearer]
    return t, geomid, face


def test_hit_fields():
    assert Hit._fields == ('t', 'geomid', 'normal', 'shading', 'uv', 'face', 'tangent')
    assert host.IntersectStages._fields == ('primitive_hit', 'mesh_bounds', 'triangle_hit')


def test_scene_has_several_tiles_and_rotated_meshes():
    mjm, _, d, scene = build(nenv=2)
    lump, turned, painted = gid(mjm, 'lump'), gid(mjm, 'turned'), gid(mjm, 'painted')
    np.testing.assert_array_equal(scene.mesh_geoms, sorted((lump, turned, painted)))
    facenum = np.asarray(mjm.mesh_facenum)[np.asarray(mjm.geom_dataid)[[lump, turned, painted]]]
    assert facenum[0] > 2 * TILE
    assert len(scene.tile_instance) == sum(-(-int(count) // TILE) for count in facenum)
    _, xmat = rotations(d)
    assert not np.allclose(xmat[0, turned], xmat[1, turned])


def test_nearest_matches_the_ray_query():
    """Random rays: the nearest geom and distance of the first-hit ray query, primitives and meshes together.

    Both take planes as one-sided (seen only from their +z side) and meshes from both sides. Where the two pick
    different geoms the distances must be equal (a tie)."""
    _, m, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(4), 2, 600)
    hit = trace(scene, d, origin, vec)
    dist, geomid = ray_reference.ray(m, d, origin, vec)
    found = geomid >= 0
    assert .3 < found.mean() < 1.
    assert np.isin(hit.geomid, scene.mesh_geoms).mean() > .02
    same = hit.geomid == geomid
    assert same.mean() > .99
    assert np.all((hit.geomid[~same] >= 0) & (geomid[~same] >= 0))
    np.testing.assert_array_equal(hit.geomid >= 0, found)
    np.testing.assert_allclose(hit.t[found], dist[found], rtol=1e-7)
    assert np.all(hit.t[~found] == MISS)


def test_mesh_behind_a_sphere_is_culled_by_the_primitive_distance():
    body = ('<geom name="ball" type="sphere" size=".5" pos="0 0 3"/>'
            '<geom name="lump" type="mesh" mesh="blob" pos="0 0 0"/>')
    mjm, _, d, scene = build(body)
    ball, lump = gid(mjm, 'ball'), gid(mjm, 'lump')
    offsets = np.array([(0., 0.), (.2, -.1), (-.25, .2), (.7, 0.), (-.75, .1)])
    origin = np.column_stack((offsets, np.full(len(offsets), 10.)))
    calls = {}
    hit = trace(scene, d, origin, [DOWN] * len(offsets), entry=lambda *args: host.trace(spies(calls), *args))
    behind = np.hypot(*offsets.T) < .5
    assert hit.geomid[0].tolist() == [ball if inside else lump for inside in behind]
    expected = 10. - 3. - np.sqrt(.25 - np.sum(offsets[behind] ** 2, axis=1))
    np.testing.assert_allclose(hit.t[0, behind], expected, rtol=1e-12)
    np.testing.assert_array_equal(hit.face[0, behind], -1)
    limit, rows = calls['bounds']
    # The mesh pass sees the primitive distance as its limit, so no tile of the hidden mesh is a candidate.
    np.testing.assert_array_equal(limit[0, behind], hit.t[0, behind])
    assert np.all(limit[0, ~behind] == MISS)
    assert not np.isin(rows.ray, np.flatnonzero(behind)).any()
    assert np.isin(np.flatnonzero(~behind), rows.ray).all()
    assert calls['triangles'] and all(np.all(t_max == MISS) for _, t_max in calls['triangles'])


def test_hit_points_lie_on_the_reported_face():
    mjm, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(5), 2, 600)
    hit = trace(scene, d, origin, vec)
    mesh = np.isin(hit.geomid, scene.mesh_geoms)
    assert mesh.sum() > 15
    np.testing.assert_array_equal(hit.face >= 0, mesh)
    # The face belongs to the mesh of the geom hit.
    dataid = np.asarray(mjm.geom_dataid)[hit.geomid[mesh]]
    start = np.asarray(mjm.mesh_faceadr)[dataid]
    assert np.all((hit.face[mesh] >= start) & (hit.face[mesh] < start + np.asarray(mjm.mesh_facenum)[dataid]))
    local = local_points(d, hit, origin, vec)[mesh]
    corners = np.asarray(scene.corner_vertex, np.float64)[hit.face[mesh]]
    e1, e2, rel = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], local - corners[:, 0]
    normal = np.cross(e1, e2)
    area2 = np.sum(normal * normal, axis=-1)
    np.testing.assert_allclose(np.sum(rel * normal, axis=-1) / np.sqrt(area2), 0, atol=1e-9)
    b1 = np.sum(np.cross(rel, e2) * normal, axis=-1) / area2
    b2 = np.sum(np.cross(e1, rel) * normal, axis=-1) / area2
    assert np.all(b1 >= -1e-7) and np.all(b2 >= -1e-7) and np.all(b1 + b2 <= 1 + 1e-7)
    # The geometric normal is the rotated face normal by winding.
    _, xmat = rotations(d)
    env = np.nonzero(mesh)[0]
    world = np.einsum('nij,nj->ni', xmat[env, hit.geomid[mesh]], normal / np.sqrt(area2)[:, None])
    np.testing.assert_allclose(hit.normal[mesh], world, atol=1e-9)
    # Primitives: no face, the shading normal is the geometric one, planes give their local x and y.
    primitive = (hit.geomid >= 0) & ~mesh
    np.testing.assert_array_equal(hit.face[primitive], -1)
    np.testing.assert_array_equal(hit.shading[primitive], hit.normal[primitive])
    floor = hit.geomid == gid(mjm, 'floor')
    assert floor.any()
    np.testing.assert_allclose(hit.uv[floor], local_points(d, hit, origin, vec)[floor][:, :2], atol=1e-9)


def test_normals_are_unit_and_on_the_same_side():
    _, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(6), 2, 600, radius=15.)
    hit = trace(scene, d, origin, vec)
    found = hit.geomid >= 0
    np.testing.assert_allclose(np.linalg.norm(hit.normal[found], axis=-1), 1, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(hit.shading[found], axis=-1), 1, atol=1e-9)
    assert np.all(np.sum(hit.normal[found] * hit.shading[found], axis=-1) >= 0)
    # Every ray starts outside every closed surface, so the outward normals face the rays.
    assert np.all(np.sum(hit.normal[found] * vec[found], axis=-1) <= 1e-9)
    assert not hit.normal[~found].any() and not hit.shading[~found].any() and not hit.uv[~found].any()


def test_uv_interpolation_on_a_textured_mesh():
    """The crate's texture coordinates are affine in the vertex position (in whatever frame the model keeps the
    mesh), so the interpolated uv equals that affine map at the local hit point."""
    mjm, _, d, scene = build()
    painted = gid(mjm, 'painted')
    mesh = int(mjm.geom_dataid[painted])
    start, count = int(mjm.mesh_faceadr[mesh]), int(mjm.mesh_facenum[mesh])
    corners = np.asarray(scene.corner_vertex, np.float64)[start:start + count].reshape(-1, 3)
    coords = np.asarray(scene.corner_uv, np.float64)[start:start + count].reshape(-1, 2)
    assert np.ptp(coords, axis=0).min() > .1
    design = np.column_stack((corners, np.ones(len(corners))))
    affine, *_ = np.linalg.lstsq(design, coords, rcond=None)
    np.testing.assert_allclose(design @ affine, coords, atol=1e-9)
    rng = np.random.default_rng(7)
    center = np.asarray(d.geom_xpos, np.float64)[0, painted]
    w = unit(rng.normal(size=(200, 3)) + np.array([0., 0., .8]))
    target = center + rng.uniform(-.2, .2, size=(200, 3))
    origin = target + 4. * w
    hit = trace(scene, d, origin, -w)
    on = hit.geomid[0] == painted
    assert on.mean() > .8
    local = local_points(d, hit, origin[None], -w[None])[0, on]
    want = np.column_stack((local, np.ones(len(local)))) @ affine
    np.testing.assert_allclose(hit.uv[0, on], want, atol=1e-9)
    # A mesh without texture coordinates gives zero uv.
    blobs = np.isin(hit.geomid, [gid(mjm, 'lump'), gid(mjm, 'turned')])
    assert not hit.uv[blobs].any()


def test_t_max_limits_shadow_style_queries():
    """Segments from above the lump down to the floor: occluded within the segment, free when it ends early."""
    mjm, _, d, scene = build()
    lump, floor = gid(mjm, 'lump'), gid(mjm, 'floor')
    xy = np.array([(0., 0.), (.3, .1), (-.4, -.2), (.1, .3)])
    origin = np.column_stack((xy, np.full(len(xy), 3.)))
    down = [DOWN] * len(xy)
    free = trace(scene, d, origin, down)
    assert np.all(free.geomid[0] == lump)
    t_lump = free.t[0]
    assert np.all(t_lump < 2.)
    # Shadow ray to the floor point: blocked by the lump.
    blocked = trace(scene, d, origin, down, t_max=np.full((1, len(xy)), 3. - 1e-6))
    assert np.all(blocked.geomid[0] == lump)
    np.testing.assert_allclose(blocked.t[0], t_lump, rtol=1e-12)
    # A segment ending before the lump sees nothing; the limit is exclusive.
    short = trace(scene, d, origin, down, t_max=(t_lump * (1 - 1e-9))[None])
    assert np.all(short.geomid[0] == -1) and np.all(short.t[0] == MISS) and np.all(short.face[0] == -1)
    just = trace(scene, d, origin, down, t_max=(t_lump * (1 + 1e-9))[None])
    assert np.all(just.geomid[0] == lump)
    # Away from the lump the floor is hit at 3 only when the segment reaches past it.
    aside = np.array([[4., 4., 3.], [4., -4., 3.]])
    reach = trace(scene, d, aside, [DOWN] * 2, t_max=np.array([[3. + 1e-6, 3. - 1e-6]]))
    assert reach.geomid[0].tolist() == [floor, -1]


def test_equal_distances_go_to_the_smaller_instance_tile():
    """Two mesh geoms with the same mesh and pose, and a triangle stage that reports every hit at distance 5 (beyond
    every tile entry, so no row is skipped): every candidate row with a hit ties, and each ray keeps the row of the
    smallest instance tile index."""
    body = ('<geom name="first" type="mesh" mesh="blob" pos="0 0 1" euler="0 0 20"/>'
            '<geom name="second" type="mesh" mesh="blob" pos="0 0 1" euler="0 0 20"/>')
    mjm, _, d, scene = build(body)
    first, second = gid(mjm, 'first'), gid(mjm, 'second')
    np.testing.assert_array_equal(scene.mesh_geoms, [first, second])

    def level(scene, table, local_pnt, local_vec, t_max, valid):
        rows = triangle_reference.triangle_hit(scene, table, local_pnt, local_vec, t_max, valid)
        return rows._replace(t=np.where(rows.face >= 0, 5., rows.t).astype(rows.t.dtype))

    stages = host.IntersectStages(primitive_reference.primitive_hit, bounds_reference.mesh_bounds, level)
    xy = np.random.default_rng(8).uniform(-.5, .5, size=(50, 2)) * (1., .6)
    pnt, vec = rays(d, np.column_stack((xy, np.full(50, 5.))), [DOWN] * 50)
    hit = host.trace(stages, scene, d.geom_xpos, d.geom_xmat, pnt, vec, MISS, True)
    true = reference.intersect(scene, d.geom_xpos, d.geom_xmat, pnt, vec, MISS, True)
    assert np.all(hit.geomid[0] == first) and np.all(hit.t[0] == 5.)
    assert np.all(np.isin(true.geomid[0], [first, second]))
    # Expected: per ray, the face of its candidate row with a hit and the smallest instance tile index.
    bounds = bounds_reference.mesh_bounds(scene, d.geom_xpos, d.geom_xmat, pnt, vec, np.full((1, 50), MISS),
                                          np.ones((1, 50), bool))
    assert np.all(bounds.entry < 5.)
    ray, tile = bounds.ray, bounds.tile
    rows = triangle_reference.triangle_hit(scene, np.asarray(scene.tile_table)[tile], bounds.local_pnt,
                                           bounds.local_vec, np.full(len(ray), MISS), np.ones(len(ray), bool))
    for lane in range(50):
        mine = (ray == lane) & (rows.face >= 0)
        assert mine.any()
        assert hit.face[0, lane] == rows.face[mine][np.argmin(tile[mine])]


# Front-to-back two-pass mesh test

COINCIDENT = '''
  <geom name="floor" type="plane" size="6 6 .1"/>
  <geom name="ball" type="sphere" size=".4" pos="1.5 0 1"/>
  <geom name="first" type="mesh" mesh="blob" pos="0 0 1" euler="0 0 20"/>
  <geom name="second" type="mesh" mesh="blob" pos="0 0 1" euler="0 0 20"/>
  <geom name="third" type="mesh" mesh="blob" pos="-.4 .3 1.2" euler="10 30 0"/>
  <geom name="painted" type="mesh" mesh="crate" pos="-1.5 -1 .8" euler="0 0 25"/>
'''


@pytest.mark.parametrize('body,nenv,seed,dtype', [(SCENE, 2, 40, np.float64), (SCENE, 3, 41, np.float32),
                                                   (COINCIDENT, 2, 42, np.float64), (COINCIDENT, 1, 43, np.float32)])
def test_two_passes_equal_one_test_of_every_candidate(body, nenv, seed, dtype):
    """Random rays and limits: distance, geom and face equal those of testing every candidate row at once, also
    for coincident meshes, where every hit ties and the smaller instance tile must win."""
    mjm, _, d, scene = build(body, nenv=nenv, dtype=dtype)
    rng = np.random.default_rng(seed)
    origin, vec = random_rays(rng, nenv, 500)
    pnt, vec = rays(d, origin, vec)
    t_max = np.where(rng.random((nenv, 500)) < .3, rng.uniform(5., 14., (nenv, 500)), MISS).astype(dtype)
    valid = rng.random((nenv, 500)) < .9
    hit = reference.intersect(scene, d.geom_xpos, d.geom_xmat, pnt, vec, t_max, valid)
    t, geomid, face = single_pass(scene, d, pnt, vec, t_max, valid)
    assert np.isin(geomid, scene.mesh_geoms).sum() > 20
    np.testing.assert_array_equal(hit.geomid, geomid)
    np.testing.assert_array_equal(hit.face, face)
    np.testing.assert_array_equal(hit.t, t)
    if body is COINCIDENT:
        assert np.any(hit.geomid == gid(mjm, 'first')) and not np.any(hit.geomid == gid(mjm, 'second'))


def test_pass_two_skips_rows_behind_the_first_hit():
    """Rays down through overlapping meshes: pass 1 tests one row per ray, pass 2 only rows that start no later
    than the first hit, and the result equals one test of every candidate."""
    mjm, _, d, scene = build(COINCIDENT)
    rng = np.random.default_rng(44)
    xy = rng.uniform(-.4, .4, size=(120, 2))
    pnt, vec = rays(d, np.column_stack((xy, np.full(120, 6.))), [DOWN] * 120)
    calls = {}
    hit = host.trace(spies(calls), scene, d.geom_xpos, d.geom_xmat, pnt, vec, MISS, True)
    _, rows = calls['bounds']
    passes = calls['triangles']
    assert len(passes) == 2
    assert len(passes[0][0]) == np.unique(rows.ray).size
    tested = len(passes[0][0]) + len(passes[1][0])
    assert tested < len(rows.env)
    # Every row left out starts beyond the ray's hit.
    beyond = rows.entry > hit.t[0, rows.ray]
    assert beyond.sum() >= len(rows.env) - tested
    t, geomid, face = single_pass(scene, d, pnt, vec, np.full((1, 120), MISS), np.ones((1, 120), bool))
    np.testing.assert_array_equal(hit.t, t)
    np.testing.assert_array_equal(hit.face, face)
    np.testing.assert_array_equal(hit.geomid, geomid)


def test_no_candidate_rows_calls_no_triangle_test():
    mjm, _, d, scene = build(COINCIDENT)
    pnt, vec = rays(d, [(4., 4., 3.), (-4., 4., 3.)], [DOWN] * 2)
    calls = {}
    hit = host.trace(spies(calls), scene, d.geom_xpos, d.geom_xmat, pnt, vec, MISS, True)
    assert len(calls['bounds'][1].env) == 0 and 'triangles' not in calls
    assert np.all(hit.geomid[0] == gid(mjm, 'floor'))


# Tangents


def test_plane_tangent_is_the_plane_x_axis():
    body = ('<geom name="tilted" type="plane" size="4 4 .1" pos=".3 -.2 .5" euler="25 -15 40"/>'
            '<geom name="ball" type="sphere" size=".3" pos="0 0 3"/>')
    mjm, _, d, scene = build(body, nenv=2)
    tilted = gid(mjm, 'tilted')
    _, xmat = rotations(d)
    frame = xmat[:, tilted]
    center = np.asarray(d.geom_xpos, np.float64)[:, tilted]
    offset = np.random.default_rng(45).uniform(-2, 2, size=(2, 60, 2))
    origin = (center[:, None] + offset[..., :1] * frame[:, None, :, 0] + offset[..., 1:] * frame[:, None, :, 1]
              + 6. * frame[:, None, :, 2])
    hit = trace(scene, d, origin, np.broadcast_to(-frame[:, None, :, 2], origin.shape).copy())
    plane = hit.geomid == tilted
    assert plane.sum() > 80
    env = np.nonzero(plane)[0]
    np.testing.assert_allclose(hit.tangent[plane][:, :3], frame[env, :, 0], atol=1e-12)
    np.testing.assert_allclose(np.sum(hit.tangent[plane][:, :3] * hit.shading[plane], axis=-1), 0, atol=1e-12)
    np.testing.assert_array_equal(hit.tangent[plane][:, 3], 1)
    ball = hit.geomid == gid(mjm, 'ball')
    assert ball.any() and not hit.tangent[ball][:, :3].any()
    np.testing.assert_array_equal(hit.tangent[ball][:, 3], 1)


def test_mesh_tangents_follow_the_face_tangent_table():
    """Textured mesh hits carry the scene's face tangent rotated by the geom pose and made perpendicular to the
    shading normal, and the face's handedness; meshes without texture coordinates and other primitives give a
    zero direction and +1, misses all zeros."""
    mjm, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(46), 2, 800)
    hit = trace(scene, d, origin, vec)
    painted = hit.geomid == gid(mjm, 'painted')
    assert painted.sum() > 5
    table = np.asarray(scene.face_tangent, np.float64)
    assert np.all(np.linalg.norm(table[hit.face[painted], :3], axis=-1) > .5)
    _, xmat = rotations(d)
    env = np.nonzero(painted)[0]
    world = np.einsum('nij,nj->ni', xmat[env, hit.geomid[painted]], table[hit.face[painted], :3])
    shading = hit.shading[painted]
    want = world - np.sum(world * shading, axis=-1, keepdims=True) * shading
    want /= np.linalg.norm(want, axis=-1, keepdims=True)
    along = hit.tangent[painted]
    np.testing.assert_allclose(along[:, :3], want, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(along[:, :3], axis=-1), 1, atol=1e-12)
    np.testing.assert_allclose(np.sum(along[:, :3] * shading, axis=-1), 0, atol=1e-12)
    np.testing.assert_array_equal(along[:, 3], table[hit.face[painted], 3])
    floor = hit.geomid == gid(mjm, 'floor')
    assert floor.any()
    np.testing.assert_allclose(hit.tangent[floor], np.broadcast_to([1., 0., 0., 1.], (floor.sum(), 4)), atol=1e-12)
    blobs = np.isin(hit.geomid, [gid(mjm, 'lump'), gid(mjm, 'turned')])
    others = np.isin(hit.geomid, [gid(mjm, name) for name in ('ball', 'pill', 'block', 'can')])
    assert blobs.any() and others.any()
    assert not hit.tangent[blobs][:, :3].any() and not hit.tangent[others][:, :3].any()
    np.testing.assert_array_equal(hit.tangent[blobs][:, 3], 1)
    np.testing.assert_array_equal(hit.tangent[others][:, 3], 1)
    assert not hit.tangent[hit.geomid < 0].any()


def crate_rays(mjm, d):
    """Rays straight down onto the painted crate's top face and straight up onto its bottom face (40 each).

    The crate's texture coordinates are an affine map of the position whose v grows with y and shrinks with z:
    about the outward winding normals the top face is right-handed and the bottom face is mirrored. The upward
    rays start between the floor (z = 0) and the crate (bottom at z = .5).
    """
    center = np.asarray(d.geom_xpos, np.float64)[0, gid(mjm, 'painted')]
    offset = np.random.default_rng(47).uniform(-.15, .15, size=(40, 2))
    top = np.column_stack((center[0] + offset[:, 0], center[1] + offset[:, 1], np.full(40, 3.)))
    bottom = top.copy()
    bottom[:, 2] = .2
    origin = np.concatenate((top, bottom))
    vec = np.concatenate((np.tile(DOWN, (40, 1)), np.tile((0., 0., 1.), (40, 1))))
    return origin, vec


def test_mesh_hits_carry_the_face_handedness():
    """Column 3 of the tangent is the face's ``w``: +1 on the right-handed top face, -1 on the mirrored bottom
    face, as the sign of ``r = d1.u d2.v - d2.u d1.v`` of the face's corner texture coordinates gives."""
    mjm, _, d, scene = build()
    hit = trace(scene, d, *crate_rays(mjm, d))
    assert np.all(hit.geomid == gid(mjm, 'painted'))
    table = np.asarray(scene.face_tangent, np.float64)
    np.testing.assert_array_equal(hit.tangent[..., 3], table[hit.face, 3])
    corner = np.asarray(scene.corner_uv, np.float64)[hit.face]
    d1, d2 = corner[..., 1, :] - corner[..., 0, :], corner[..., 2, :] - corner[..., 0, :]
    r = d1[..., 0] * d2[..., 1] - d2[..., 0] * d1[..., 1]
    np.testing.assert_array_equal(hit.tangent[..., 3], np.where(r < 0, -1., 1.))
    np.testing.assert_array_equal(hit.tangent[0, :40, 3], 1)
    np.testing.assert_array_equal(hit.tangent[0, 40:, 3], -1)
    # The direction follows increasing u on both faces: the handedness does not change it.
    np.testing.assert_allclose(np.linalg.norm(hit.tangent[..., :3], axis=-1), 1, atol=1e-12)


def test_face_tangent_table_without_handedness_reads_as_right_handed():
    """A scene whose ``face_tangent`` has width 3 gives the same hits and directions, with ``w = +1`` on every hit."""
    mjm, _, d, scene = build()
    origin, vec = crate_rays(mjm, d)
    want = trace(scene, d, origin, vec)
    narrow = dataclasses.replace(scene, face_tangent=np.asarray(scene.face_tangent)[:, :3])
    got = trace(narrow, d, origin, vec)
    for field in Hit._fields:
        if field != 'tangent':
            np.testing.assert_array_equal(getattr(got, field), getattr(want, field))
    np.testing.assert_array_equal(got.tangent[..., :3], want.tangent[..., :3])
    assert np.any(want.tangent[..., 3] < 0)
    np.testing.assert_array_equal(got.tangent[..., 3], np.where(got.geomid >= 0, 1., 0.))


def test_tangent_gram_schmidt_and_missing_tables():
    normal = np.array([[0., 0., 1.], [0., 0., 1.], [0., 1., 0.]])
    tangent = host._tangent(np.array([[1., 0., .5], [0., 0., 2.], [0., 0., 0.]]), normal)
    np.testing.assert_allclose(tangent, [[1., 0., 0.], [0., 0., 0.], [0., 0., 0.]], atol=1e-15)
    # Scene tables without face tangents give zero directions, w = +1, and leave the other attributes alone.
    _, _, _, scene = build()
    face = np.arange(4)
    bare = SimpleNamespace(corner_vertex=scene.corner_vertex, corner_normal=scene.corner_normal,
                           corner_uv=scene.corner_uv)
    rotation = np.broadcast_to(np.eye(3), (4, 3, 3))
    bary = np.full((4, 2), .25)
    *without, zero = host._mesh_attributes(bare, rotation, face, bary)
    *with_table, _ = host._mesh_attributes(scene, rotation, face, bary)
    assert zero.shape == (4, 4) and not zero[:, :3].any()
    np.testing.assert_array_equal(zero[:, 3], 1)
    for left, right in zip(without, with_table, strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize('body', [PRIMITIVES_ONLY, '<geom name="floor" type="plane" size="6 6 .1"/>'])
def test_scenes_without_visible_meshes(body):
    """No mesh tiles: the mesh stages are never called and the result is the primitive hit."""
    _, _, d, scene = build(body, nenv=2)
    assert len(scene.mesh_geoms) == 0 and len(scene.tile_instance) == 0
    origin, vec = random_rays(np.random.default_rng(9), 2, 200)
    calls = {}
    hit = trace(scene, d, origin, vec, entry=lambda *args: host.trace(spies(calls), *args))
    assert calls == {}
    prim = trace(scene, d, origin, vec, entry=primitive_reference.primitive_hit)
    for field in ('t', 'geomid', 'normal', 'uv'):
        np.testing.assert_array_equal(getattr(hit, field), getattr(prim, field))
    np.testing.assert_array_equal(hit.shading, hit.normal)
    np.testing.assert_array_equal(hit.face, -1)
    floor = hit.geomid == 0
    assert floor.any() and not hit.tangent[~floor][:, :3].any()
    np.testing.assert_allclose(hit.tangent[floor], np.broadcast_to([1., 0., 0., 1.], (floor.sum(), 4)), atol=1e-12)
    np.testing.assert_array_equal(hit.tangent[..., 3], np.where(hit.geomid >= 0, 1., 0.))


def test_invalid_lanes_are_misses_and_do_not_change_valid_lanes():
    _, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(10), 2, 200)
    valid = np.random.default_rng(11).random((2, 200)) < .5
    full = trace(scene, d, origin, vec)
    origin[~valid] = np.nan
    part = trace(scene, d, origin, vec, valid=valid)
    assert np.all(part.t[~valid] == MISS) and np.all(part.geomid[~valid] == -1) and np.all(part.face[~valid] == -1)
    assert not part.normal[~valid].any() and not part.shading[~valid].any() and not part.uv[~valid].any()
    assert not part.tangent[~valid].any()
    for field in ('geomid', 'face'):
        np.testing.assert_array_equal(getattr(part, field)[valid], getattr(full, field)[valid])
    for field in ('t', 'normal', 'shading', 'uv', 'tangent'):
        np.testing.assert_allclose(getattr(part, field)[valid], getattr(full, field)[valid], rtol=1e-12, atol=1e-12)
    none = trace(scene, d, origin, vec, valid=False)
    assert np.all(none.geomid == -1) and np.all(none.t == MISS)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shapes_and_dtypes(dtype):
    _, _, d, scene = build(nenv=2, dtype=dtype)
    origin, vec = random_rays(np.random.default_rng(12), 2, 9)
    hit = trace(scene, d, origin, vec)
    for field, shape in (('t', (2, 9)), ('normal', (2, 9, 3)), ('shading', (2, 9, 3)), ('uv', (2, 9, 2)),
                         ('tangent', (2, 9, 4))):
        assert getattr(hit, field).shape == shape and getattr(hit, field).dtype == dtype
    for field in ('geomid', 'face'):
        assert getattr(hit, field).shape == (2, 9) and getattr(hit, field).dtype == np.int32
    empty = trace(scene, d, np.zeros((2, 0, 3)), np.zeros((2, 0, 3)))
    assert empty.t.shape == (2, 0) and empty.shading.shape == (2, 0, 3) and empty.face.shape == (2, 0)
    assert empty.tangent.shape == (2, 0, 4)


@pytest.mark.parametrize('change,error', [
    (dict(ray_pnt=np.zeros((1, 2, 3), np.int64), ray_vec=np.zeros((1, 2, 3), np.int64)), TypeError),
    (dict(ray_vec=np.zeros((1, 3, 3))), ValueError),
    (dict(ray_pnt=np.zeros((2, 3))), ValueError),
    (dict(valid=np.ones((1, 2), np.int32)), TypeError),
    (dict(valid=np.ones((1, 3), bool)), ValueError),
    (dict(t_max=np.full((1, 2), 'far')), TypeError),
])
def test_rejects_bad_inputs(change, error):
    _, _, d, scene = build()
    arguments = dict(ray_pnt=np.zeros((1, 2, 3)), ray_vec=np.tile(np.array(DOWN), (1, 2, 1)),
                     t_max=np.full((1, 2), MISS), valid=np.ones((1, 2), bool))
    arguments.update(change)
    with pytest.raises(error, match='pathtrace_intersect'):
        reference.intersect(scene, d.geom_xpos, d.geom_xmat, **arguments)


def test_flat_rotations_and_unbounded_limits():
    """``geom_xmat`` as (nenv, ngeom, 9) and a limit above ``MISS`` give the same result."""
    _, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(13), 2, 100)
    want = trace(scene, d, origin, vec)
    flat = reference.intersect(scene, d.geom_xpos, np.asarray(d.geom_xmat).reshape(2, -1, 9), origin, vec,
                               np.inf, True)
    for field in Hit._fields:
        np.testing.assert_array_equal(getattr(flat, field), getattr(want, field))


# Kernel against reference (NKI simulator)


def close_to_reference(want, got, rays_vec):
    """Geom ids agree away from ties and grazing edges; distances, normals and uv agree where geom and face do."""
    same = got.geomid == want.geomid
    differ = ~same
    assert differ.sum() <= max(2, int(.01 * same.size))
    both = differ & (got.geomid >= 0) & (want.geomid >= 0)
    np.testing.assert_allclose(got.t[both], want.t[both], rtol=1e-3)
    found = same & (want.geomid >= 0)
    np.testing.assert_allclose(got.t[found], want.t[found], rtol=1e-4)
    assert np.all(got.t[same & (want.geomid < 0)] == MISS)
    face = found & (got.face == want.face)
    assert face.sum() >= .98 * found.sum()
    for field in ('normal', 'shading', 'uv', 'tangent'):
        np.testing.assert_allclose(getattr(got, field)[face], getattr(want, field)[face], atol=1e-3)
    assert np.all(np.sum(got.normal[found] * rays_vec[found], axis=-1) <= 1e-3)


@pytest.mark.simulator
@pytest.mark.parametrize('nray', [1, 130, 300])
def test_kernel_matches_reference(nray):
    from neuron_sim.render.pathtrace.pathtrace_intersect import kernel
    _, _, d, scene = build(nenv=2, dtype=np.float32)
    rng = np.random.default_rng(20 + nray)
    origin, vec = random_rays(rng, 2, nray)
    origin, vec = origin.astype(np.float32), vec.astype(np.float32)
    t_max = np.where(rng.random((2, nray)) < .3, rng.uniform(2., 14., (2, nray)), MISS).astype(np.float32)
    valid = rng.random((2, nray)) < .9
    want = trace(scene, d, origin, vec, t_max, valid)
    got = trace(scene, d, origin, vec, t_max, valid, entry=kernel.intersect)
    for field in Hit._fields:
        assert getattr(got, field).dtype == getattr(want, field).dtype
        assert getattr(got, field).shape == getattr(want, field).shape
    assert np.all(got.geomid[~valid] == -1) and np.all(got.t[~valid] == MISS)
    close_to_reference(want, got, vec)


@pytest.mark.simulator
def test_kernel_textured_mesh():
    from neuron_sim.render.pathtrace.pathtrace_intersect import kernel
    mjm, _, d, scene = build(dtype=np.float32)
    rng = np.random.default_rng(30)
    center = np.asarray(d.geom_xpos, np.float64)[0, gid(mjm, 'painted')]
    w = unit(rng.normal(size=(64, 3)) + np.array([0., 0., .8]))
    target = center + rng.uniform(-.2, .2, size=(64, 3))
    origin = (target + 4. * w).astype(np.float32)
    want = trace(scene, d, origin, -w)
    got = trace(scene, d, origin, -w, entry=kernel.intersect)
    close_to_reference(want, got, -w[None])


@pytest.mark.simulator
def test_kernel_mirrored_face_handedness():
    """The kernel composition gives the reference's texture handedness on the crate's top and bottom faces."""
    from neuron_sim.render.pathtrace.pathtrace_intersect import kernel
    mjm, _, d, scene = build(dtype=np.float32)
    origin, vec = crate_rays(mjm, d)
    want = trace(scene, d, origin, vec)
    got = trace(scene, d, origin, vec, entry=kernel.intersect)
    assert got.tangent.shape == want.tangent.shape == (1, 80, 4)
    np.testing.assert_array_equal(got.face, want.face)
    np.testing.assert_array_equal(got.tangent[..., 3], want.tangent[..., 3])
    assert np.any(got.tangent[..., 3] < 0) and np.any(got.tangent[..., 3] > 0)


@pytest.mark.simulator
def test_kernel_takes_float32_only():
    from neuron_sim.render.pathtrace.pathtrace_intersect import kernel
    _, _, d, scene = build(dtype=np.float64)
    with pytest.raises(TypeError, match='float32'):
        trace(scene, d, [(0., 0., 5.)], [DOWN], entry=kernel.intersect)
