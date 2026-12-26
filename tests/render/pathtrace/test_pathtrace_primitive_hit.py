"""Primitive hit stage of the path tracer: known distances and normals of every primitive type, one-sided and
bounded planes, the distance limit, the tie rule, invalid lanes, the bounding-sphere level, agreement with the
first-hit ray query, input checks, and the kernel against the reference in the NKI simulator.
"""

import math

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.ray import reference as ray_reference
from neuron_sim.render.pathtrace.pathtrace_primitive_hit import reference
from neuron_sim.render.pathtrace.pathtrace_primitive_hit.static import PrimitiveHit
from neuron_sim.render.pathtrace.pathtrace_scene import host
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, PathTrace
from neuron_sim.runtime import loader
from neuron_sim.types import GeomType

CAMERA = '<camera name="eye" pos="0 -8 2" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'

SHAPES = '''
  <geom name="floor" type="plane" size="0 0 1" pos="0 0 -1"/>
  <geom name="ball" type="sphere" size=".5" pos="-3 0 1"/>
  <geom name="pill" type="capsule" size=".3 .4" pos="-1.5 0 1"/>
  <geom name="egg" type="ellipsoid" size=".3 .4 .5" pos="0 0 1"/>
  <geom name="can" type="cylinder" size=".4 .3" pos="1.5 0 1"/>
  <geom name="crate" type="box" size=".3 .4 .5" pos="3 0 1"/>
  <geom name="tile" type="plane" size=".5 .5 .1" pos="6 0 0" euler="0 0 30"/>
  <body name="free" pos="0 2.5 1">
    <freejoint/>
    <geom name="tilted" type="box" size=".2 .3 .4" euler="10 20 30"/>
  </body>
  <body name="spinner" pos="0 5.5 1">
    <freejoint/>
    <geom name="rod" type="cylinder" size=".1 .5" euler="40 0 0"/>
  </body>
'''

DOWN, UP, NORTH, WEST = (0., 0., -1.), (0., 0., 1.), (0., 1., 0.), (-1., 0., 0.)


def build(body=SHAPES, nenv=1, dtype=np.float64):
    """Model, engine model, batch data and scene; environment e moves and turns every free body by e steps.

    Contact is off: the stage only reads poses, and the scene pairs a cylinder and an ellipsoid with boxes, which
    have no contact routine (docs/known-limits.md)."""
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco><option><flag contact="disable"/></option><worldbody>{CAMERA}{body}</worldbody></mujoco>')
    states = []
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        for address in mjm.jnt_qposadr[mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE]:
            state.qpos[address:address + 3] += (.3 * env, -.2 * env, .1 * env)
            turn = np.array([1., .1 * env, .2 * env, -.15 * env])
            state.qpos[address + 3:address + 7] = turn / np.linalg.norm(turn)
        mujoco.mj_forward(mjm, state)
        states.append(state)
    m = loader.put_model(mjm)
    d = loader.put_data(mjm, states, m, dtype)
    return mjm, m, d, host.scene(m, PathTrace())


def gid(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def trace(scene, d, pnt, vec, t_max=MISS, valid=True, module=reference):
    """Run the stage on rays given as (nray, 3) (the same rays in every environment) or (nenv, nray, 3)."""
    dtype = d.geom_xpos.dtype
    nenv = d.geom_xpos.shape[0]
    pnt, vec = np.asarray(pnt, dtype), np.asarray(vec, dtype)
    if pnt.ndim == 2:
        pnt, vec = (np.broadcast_to(value, (nenv, *value.shape)).copy() for value in (pnt, vec))
    shape = pnt.shape[:2]
    t_max = np.broadcast_to(np.asarray(t_max, dtype), shape)
    valid = np.broadcast_to(np.asarray(valid, bool), shape)
    return module.primitive_hit(scene, d.geom_xpos, d.geom_xmat, pnt, vec, t_max, valid)


def unit(vectors):
    vectors = np.asarray(vectors, np.float64)
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def brute(scene, d, pnt, vec, scale=1.):
    """Float64 distances (nenv, nray, K) of every visible primitive, without the bounding-sphere level, ordered by
    geom id (inf for a miss), and the ids (K,). ``scale`` multiplies every half size."""
    ids = np.sort(np.concatenate([group for _, group in scene.primitives]))
    xpos = np.asarray(d.geom_xpos, np.float64)
    xmat = np.asarray(d.geom_xmat, np.float64).reshape(*xpos.shape[:2], 3, 3)
    pnt, vec = np.asarray(pnt, np.float64), np.asarray(vec, np.float64)
    columns = []
    for geom in ids:
        rotation = xmat[:, geom]
        local_pnt = np.einsum('eri,eij->erj', pnt - xpos[:, geom][:, None], rotation)
        local_vec = np.einsum('eri,eij->erj', vec, rotation)
        size = np.asarray(scene.geom_size[geom], np.float64) * scale
        dist = ray_reference.ray_geom(size, local_pnt, local_vec, GeomType(int(scene.geom_type[geom])))
        columns.append(np.where(dist >= 0, dist, np.inf))
    return np.stack(columns, axis=-1), ids


def random_rays(rng, nenv, nray, radius=12.):
    """Rays from a sphere around the scene towards random points in it; one in five points away (a miss or a
    floor hit)."""
    direction = unit(rng.normal(size=(nenv, nray, 3)))
    origin = np.array([0., 0., 1.]) + radius * direction
    target = rng.uniform((-4., -3.5, -1.5), (4., 3.5, 2.5), size=(nenv, nray, 3))
    vec = unit(target - origin)
    away = rng.random((nenv, nray)) < .2
    vec[away] = unit(rng.normal(size=(int(away.sum()), 3)))
    return origin, vec


# Known hits


C30, S30 = math.cos(math.radians(30)), math.sin(math.radians(30))
SIDE = math.sqrt(.25 - .01)
CAP = math.sqrt(.09 - .01)

KNOWN = [
    # name, origin, direction, distance, world normal, uv
    ('floor', (10., 10., 5.), DOWN, 6., UP, (10., 10.)),
    ('ball', (-3., 0., 11.), DOWN, 9.5, UP, (0., 0.)),
    ('ball', (-3., -10., 1.), NORTH, 9.5, (0., -1., 0.), (0., 0.)),
    ('ball', (-10., 0., 1.1), (1., 0., 0.), 7. - SIDE, (-SIDE / .5, 0., .2), (0., 0.)),
    ('pill', (-1.5, 0., 11.), DOWN, 9.3, UP, (0., 0.)),
    ('pill', (-1.5, -10., 1.), NORTH, 9.7, (0., -1., 0.), (0., 0.)),
    ('pill', (-1.4, 0., 11.), DOWN, 11. - 1.4 - CAP, (.1 / .3, 0., CAP / .3), (0., 0.)),
    ('egg', (0., 0., 11.), DOWN, 9.5, UP, (0., 0.)),
    ('egg', (0., -10., 1.), NORTH, 9.6, (0., -1., 0.), (0., 0.)),
    ('can', (1.5, 0., 11.), DOWN, 9.7, UP, (0., 0.)),
    ('can', (1.5, -10., 1.), NORTH, 9.6, (0., -1., 0.), (0., 0.)),
    ('can', (1.5, -10., 1.29), NORTH, 9.6, (0., -1., 0.), (0., 0.)),
    ('can', (1.5, 0., -.5), UP, 1.2, DOWN, (0., 0.)),
    ('crate', (3., 0., 11.), DOWN, 9.5, UP, (0., 0.)),
    ('crate', (3., -10., 1.), NORTH, 9.6, (0., -1., 0.), (0., 0.)),
    ('crate', (10., 0., 1.), WEST, 6.7, (1., 0., 0.), (0., 0.)),
    ('tile', (6.2, .1, 5.), DOWN, 5., UP, (C30 * .2 + S30 * .1, -S30 * .2 + C30 * .1)),
    ('floor', (6.9, 0., 5.), DOWN, 6., UP, (6.9, 0.)),
]


@pytest.mark.parametrize('name,origin,direction,distance,normal,uv', KNOWN)
def test_known_hits(name, origin, direction, distance, normal, uv):
    mjm, _, d, scene = build()
    hit = trace(scene, d, [origin], [direction])
    assert isinstance(hit, PrimitiveHit)
    assert hit.geomid[0, 0] == gid(mjm, name)
    np.testing.assert_allclose(hit.t[0, 0], distance, rtol=1e-12)
    np.testing.assert_allclose(hit.normal[0, 0], unit(normal), atol=1e-9)
    np.testing.assert_allclose(hit.uv[0, 0], uv, atol=1e-9)


def test_rotated_geoms_follow_their_pose():
    """Rays from above at the free bodies' geoms, in each environment's pose: world normals face the ray and the
    hit point lies on the surface."""
    mjm, _, d, scene = build(nenv=3)
    for name in ('tilted', 'rod'):
        geom = gid(mjm, name)
        center = d.geom_xpos[:, geom]
        origin = center + np.array([.05, .03, 8.])
        hit = trace(scene, d, origin[:, None], unit(center - origin)[:, None])
        assert np.all(hit.geomid[:, 0] == geom)
        normal = hit.normal[:, 0]
        np.testing.assert_allclose(np.linalg.norm(normal, axis=-1), 1., atol=1e-12)
        assert np.all(np.sum(normal * unit(center - origin), axis=-1) < 0)
        point = origin + hit.t[:, :1] * unit(center - origin)
        rotation = d.geom_xmat[:, geom].reshape(-1, 3, 3)
        local = np.einsum('ei,eij->ej', point - center, rotation)
        size = scene.geom_size[geom]
        if name == 'tilted':
            np.testing.assert_allclose(np.max(np.abs(local) / size, axis=-1), 1., atol=1e-9)
        else:
            radial = np.linalg.norm(local[:, :2], axis=-1)
            on_side = np.isclose(radial, size[0], atol=1e-9) & (np.abs(local[:, 2]) <= size[1] + 1e-9)
            on_cap = np.isclose(np.abs(local[:, 2]), size[1], atol=1e-9) & (radial <= size[0] + 1e-9)
            assert np.all(on_side | on_cap)


def test_planes_are_one_sided():
    mjm, _, d, scene = build()
    hit = trace(scene, d, [(10., 10., -5.), (6., 0., -.5), (10., 10., 5.)], [UP, UP, DOWN])
    assert hit.geomid[0].tolist() == [-1, -1, gid(mjm, 'floor')]
    assert hit.t[0, 0] == MISS and hit.t[0, 1] == MISS
    assert not hit.normal[0, :2].any() and not hit.uv[0, :2].any()


def test_t_max_is_exclusive():
    mjm, _, d, scene = build()
    origin, limits = [(-3., 0., 11.)] * 5, [9.5, np.nextafter(9.5, np.inf), 12., 12.5, 0.]
    hit = trace(scene, d, origin, [DOWN] * 5, t_max=np.array([limits]))
    ball = gid(mjm, 'ball')
    assert hit.geomid[0].tolist() == [-1, ball, ball, ball, -1]
    assert hit.t[0, 0] == MISS and hit.t[0, 4] == MISS
    np.testing.assert_allclose(hit.t[0, 1:4], 9.5, rtol=1e-12)
    floor = trace(scene, d, [(10., 10., 5.)] * 2, [DOWN] * 2, t_max=np.array([[6., 6.000001]]))
    assert floor.geomid[0].tolist() == [-1, gid(mjm, 'floor')]


@pytest.mark.parametrize('body,winner', [
    ('<geom name="a" type="sphere" size=".5"/><geom name="b" type="box" size=".5 .5 .5"/>', 'a'),
    ('<geom name="a" type="box" size=".5 .5 .5"/><geom name="b" type="sphere" size=".5"/>', 'a'),
    ('<geom name="a" type="sphere" size=".5"/><geom name="b" type="sphere" size=".5"/>', 'a'),
    ('<geom name="a" type="cylinder" size=".5 .5"/><geom name="b" type="box" size=".5 .5 .5"/>', 'a'),
    ('<geom name="a" type="box" size=".5 .5 .5"/><geom name="b" type="plane" size="1 1 .1" pos="0 0 .5"/>', 'a'),
])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_equal_distances_go_to_the_smaller_geom_id(body, winner, dtype):
    mjm, _, d, scene = build(body, dtype=dtype)
    hit = trace(scene, d, [(0., 0., 10.)], [DOWN])
    assert hit.geomid[0, 0] == gid(mjm, winner)
    assert hit.t[0, 0] == pytest.approx(9.5, rel=1e-6)
    np.testing.assert_allclose(hit.normal[0, 0], UP, atol=1e-6)


def test_invalid_lanes_are_misses_and_do_not_change_valid_lanes():
    _, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(1), 2, 64)
    valid = np.random.default_rng(2).random((2, 64)) < .5
    full = trace(scene, d, origin, vec)
    origin[~valid] = np.nan
    part = trace(scene, d, origin, vec, valid=valid)
    assert np.all(part.t[~valid] == MISS) and np.all(part.geomid[~valid] == -1)
    assert not part.normal[~valid].any() and not part.uv[~valid].any()
    for field in PrimitiveHit._fields:
        np.testing.assert_array_equal(getattr(part, field)[valid], getattr(full, field)[valid])


def test_bounding_spheres_never_reject_a_true_hit():
    """Grazing rays at the bounding sphere of every primitive: the result equals the nearest of all exact hits."""
    rng = np.random.default_rng(3)
    _, m, d, scene = build(nenv=2)
    solids = np.concatenate([group for kind, group in scene.primitives if kind != GeomType.PLANE])
    nray = 600
    geom = rng.choice(solids, size=(2, nray))
    center = np.take_along_axis(d.geom_xpos, geom[..., None], axis=1)
    radius = np.asarray(m.geom_rbound)[geom][..., None]
    w = unit(rng.normal(size=(2, nray, 3)))
    side = unit(np.cross(w, rng.normal(size=(2, nray, 3))))
    origin = center + radius * rng.uniform(.85, 1.02, size=(2, nray, 1)) * side - 20. * w
    hit = trace(scene, d, origin, w)
    dist, ids = brute(scene, d, origin, w)
    best = np.argmin(dist, axis=-1)
    nearest = np.min(dist, axis=-1)
    found = np.isfinite(nearest)
    assert found.mean() > .3
    np.testing.assert_array_equal(hit.geomid, np.where(found, ids[best], -1))
    np.testing.assert_allclose(hit.t[found], nearest[found], rtol=1e-12)
    assert np.all(hit.t[~found] == MISS)


def test_nearest_distance_matches_the_ray_query():
    """Random rays: the same nearest geom and distance as the first-hit ray query (float64, unlimited)."""
    _, m, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(4), 2, 500)
    hit = trace(scene, d, origin, vec)
    dist, geomid = ray_reference.ray(m, d, origin, vec)
    np.testing.assert_array_equal(hit.geomid, geomid)
    found = geomid >= 0
    assert .3 < found.mean() < 1.
    np.testing.assert_allclose(hit.t[found], dist[found], rtol=1e-9)
    assert np.all(hit.t[~found] == MISS)


def test_normals_are_unit_and_face_rays_from_outside():
    _, _, d, scene = build(nenv=2)
    origin, vec = random_rays(np.random.default_rng(5), 2, 500, radius=15.)
    hit = trace(scene, d, origin, vec)
    found = hit.geomid >= 0
    np.testing.assert_allclose(np.linalg.norm(hit.normal[found], axis=-1), 1., atol=1e-9)
    assert np.all(np.sum(hit.normal[found] * vec[found], axis=-1) <= 1e-9)
    plane = np.isin(hit.geomid, [group for kind, ids in scene.primitives if kind == GeomType.PLANE for group in ids])
    assert not hit.uv[~plane].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shapes_and_dtypes(dtype):
    _, _, d, scene = build(nenv=2, dtype=dtype)
    origin, vec = random_rays(np.random.default_rng(6), 2, 7)
    hit = trace(scene, d, origin, vec)
    assert hit.t.shape == (2, 7) and hit.t.dtype == dtype
    assert hit.geomid.shape == (2, 7) and hit.geomid.dtype == np.int32
    assert hit.normal.shape == (2, 7, 3) and hit.normal.dtype == dtype
    assert hit.uv.shape == (2, 7, 2) and hit.uv.dtype == dtype
    empty = trace(scene, d, np.zeros((2, 0, 3)), np.zeros((2, 0, 3)))
    assert empty.t.shape == (2, 0) and empty.normal.shape == (2, 0, 3)


def test_scene_without_visible_primitives_misses():
    _, _, d, scene = build('<geom type="sphere" size=".5" rgba="1 1 1 0"/>')
    assert scene.primitives == ()
    hit = trace(scene, d, [(0., 0., 10.)], [DOWN])
    assert hit.geomid[0, 0] == -1 and hit.t[0, 0] == MISS


def test_hidden_groups_are_not_hit():
    body = '<geom name="a" type="sphere" size=".5"/><geom name="b" type="sphere" size=".5" pos="0 0 -2" group="3"/>'
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{CAMERA}{body}</worldbody></mujoco>')
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    m = loader.put_model(mjm)
    d = loader.put_data(mjm, [state], m, np.float64)
    scene = host.scene(m, PathTrace(geomgroup=(1, 1, 1, 0, 1, 1)))
    hit = trace(scene, d, [(0., 0., 10.), (0., 0., -10.)], [DOWN, UP])
    assert hit.geomid[0].tolist() == [gid(mjm, 'a'), gid(mjm, 'a')]


@pytest.mark.parametrize('change,error', [
    ({'ray_pnt': np.zeros((1, 2, 2))}, ValueError),
    ({'ray_vec': np.zeros((1, 3, 3))}, ValueError),
    ({'ray_pnt': np.zeros((1, 2, 3), np.int32), 'ray_vec': np.zeros((1, 2, 3), np.int32)}, TypeError),
    ({'geom_xpos': np.zeros((2, 99, 3))}, ValueError),
    ({'geom_xmat': np.zeros((1, 99, 9))}, ValueError),
    ({'t_max': np.zeros((1, 5))}, ValueError),
    ({'valid': np.ones((1, 2), np.int32)}, TypeError),
])
def test_rejects_bad_inputs(change, error):
    _, _, d, scene = build()
    arguments = dict(geom_xpos=d.geom_xpos, geom_xmat=d.geom_xmat, ray_pnt=np.zeros((1, 2, 3)),
                     ray_vec=np.tile(np.array(DOWN), (1, 2, 1)), t_max=np.full((1, 2), MISS),
                     valid=np.ones((1, 2), bool))
    arguments.update(change)
    with pytest.raises(error):
        reference.primitive_hit(scene, **arguments)


# Kernel


def _stable(scene, d, origin, vec, t_max):
    """Lanes whose hit set does not change when every primitive grows or shrinks by 0.1 %, whose nearest distance
    is not within 0.1 % of t_max, and whose two nearest distances are apart: the lanes float32 must agree on."""
    small, _ = brute(scene, d, origin, vec, scale=.999)
    large, _ = brute(scene, d, origin, vec, scale=1.001)
    exact, _ = brute(scene, d, origin, vec)
    robust = np.all(np.isfinite(small) == np.isfinite(large), axis=-1)
    ordered = np.sort(exact, axis=-1)
    nearest = ordered[..., 0]
    second = ordered[..., 1] if ordered.shape[-1] > 1 else np.full_like(nearest, np.inf)
    scale = np.maximum(1., np.where(np.isfinite(nearest), nearest, 1.))
    apart = ~np.isfinite(nearest) | (second - nearest > 1e-3 * scale)
    finite = np.where(np.isfinite(exact), exact, -np.inf)
    clear = np.all(np.abs(finite - np.asarray(t_max, np.float64)[..., None]) > 1e-3 * scale[..., None], axis=-1)
    return robust & apart & clear


@pytest.mark.simulator
@pytest.mark.parametrize('nray', [300, 130])
def test_kernel_matches_reference(nray):
    from neuron_sim.render.pathtrace.pathtrace_primitive_hit import kernel

    rng = np.random.default_rng(nray)
    _, _, d, scene = build(nenv=2, dtype=np.float32)
    origin, vec = random_rays(rng, 2, nray)
    origin, vec = origin.astype(np.float32), vec.astype(np.float32)
    t_max = np.where(rng.random((2, nray)) < .3, rng.uniform(5., 25., (2, nray)), MISS).astype(np.float32)
    valid = rng.random((2, nray)) < .9
    expected = trace(scene, d, origin, vec, t_max, valid)
    actual = trace(scene, d, origin, vec, t_max, valid, module=kernel)
    for field in PrimitiveHit._fields:
        assert getattr(actual, field).shape == getattr(expected, field).shape
    assert actual.t.dtype == np.float32 and actual.geomid.dtype == np.int32
    assert np.all(actual.t[~valid] == MISS) and np.all(actual.geomid[~valid] == -1)
    assert not actual.normal[~valid].any() and not actual.uv[~valid].any()

    stable = valid & _stable(scene, d, origin, vec, t_max)
    assert stable.sum() > .5 * valid.sum()
    np.testing.assert_array_equal(actual.geomid[stable] >= 0, expected.geomid[stable] >= 0)
    both = stable & (actual.geomid >= 0) & (expected.geomid >= 0)
    assert both.any()
    np.testing.assert_allclose(actual.t[both], expected.t[both], rtol=1e-4)
    np.testing.assert_array_equal(actual.geomid[both], expected.geomid[both])
    np.testing.assert_allclose(actual.normal[both], expected.normal[both], atol=1e-3)
    np.testing.assert_allclose(actual.uv[both], expected.uv[both], rtol=1e-4, atol=1e-3)
    assert np.all(actual.t[stable & (expected.geomid < 0)] == MISS)


@pytest.mark.simulator
def test_kernel_known_hits_and_tie_rule():
    from neuron_sim.render.pathtrace.pathtrace_primitive_hit import kernel

    mjm, _, d, scene = build(dtype=np.float32)
    origin = np.array([[case[1] for case in KNOWN]], np.float32)
    vec = np.array([[case[2] for case in KNOWN]], np.float32)
    hit = kernel.primitive_hit(scene, d.geom_xpos, d.geom_xmat, origin, vec,
                               np.full(origin.shape[:2], MISS, np.float32), np.ones(origin.shape[:2], bool))
    assert hit.geomid[0].tolist() == [gid(mjm, case[0]) for case in KNOWN]
    np.testing.assert_allclose(hit.t[0], [case[3] for case in KNOWN], rtol=1e-5)
    np.testing.assert_allclose(hit.normal[0], unit([case[4] for case in KNOWN]), atol=1e-4)
    np.testing.assert_allclose(hit.uv[0], [case[5] for case in KNOWN], atol=1e-4)

    # The plane group is merged before the box group; the box has the smaller id and the same distance.
    body = '<geom name="a" type="box" size=".5 .5 .5"/><geom name="b" type="plane" size="1 1 .1" pos="0 0 .5"/>'
    mjm, _, d, scene = build(body, dtype=np.float32)
    tie = trace(scene, d, [(0., 0., 10.)], [DOWN], module=kernel)
    assert tie.geomid[0, 0] == gid(mjm, 'a')


@pytest.mark.simulator
def test_kernel_edge_cases():
    from neuron_sim.render.pathtrace.pathtrace_primitive_hit import kernel

    _, _, d, scene = build(dtype=np.float32)
    assert kernel.build(scene, 2) is kernel.build(scene, 2)
    with pytest.raises(ValueError):
        kernel.build(scene, 0)
    with pytest.raises(TypeError):
        kernel.primitive_hit(scene, d.geom_xpos, d.geom_xmat, np.zeros((1, 2, 3)), np.zeros((1, 2, 3)),
                             np.full((1, 2), MISS), np.ones((1, 2), bool))
    empty = trace(scene, d, np.zeros((1, 0, 3)), np.zeros((1, 0, 3)), module=kernel)
    assert empty.t.shape == (1, 0) and empty.geomid.shape == (1, 0)
    none = trace(scene, d, [(0., 0., 10.)], [DOWN], valid=False, module=kernel)
    assert none.geomid[0, 0] == -1 and none.t[0, 0] == MISS
    _, _, d, hidden = build('<geom type="sphere" size=".5" rgba="1 1 1 0"/>', dtype=np.float32)
    miss = trace(hidden, d, [(0., 0., 10.)], [DOWN], module=kernel)
    assert miss.geomid[0, 0] == -1 and miss.t[0, 0] == MISS
