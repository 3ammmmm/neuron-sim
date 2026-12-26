"""Wavefront stages of the resident path tracer: camera rays against the camera lens rays (pinhole and fisheye,
pixel centres and jittered samples, lane rules), the intersection reference, hit setup against the hits it is
made from, shadow and visibility rules, cutout steps and merges against a direct trace along the ray, input
checks, and in the NKI simulator every kernel against its reference, the fused intersection on a scene with
primitives and several mesh tiles, the texture handedness of mirrored mesh faces (face table and tangent column 3),
finite outputs on all-zero lanes, the resident tile limit and one chain of
kernels through a ``Residency``.
"""

import dataclasses
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.camera_lens import reference as camera_lens
from neuron_sim.render.core.camera_lens.static import Lens
from neuron_sim.render.pathtrace.pathtrace_device.static import Lanes
from neuron_sim.render.pathtrace.pathtrace_intersect import reference as intersect_reference
from neuron_sim.render.pathtrace.pathtrace_intersect.static import Hit
from neuron_sim.render.pathtrace.pathtrace_scene import host as scene_host
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, TILE, PathTrace
from neuron_sim.render.pathtrace.pathtrace_wavefront import OPERATOR, reference
from neuron_sim.render.pathtrace.pathtrace_wavefront.static import (
    CAMERA, CUTOUT, HIT, INTERSECT, MERGE, RESIDENT_TILES, SHADOW, VISIBLE,
)
from neuron_sim.runtime import loader

WIDTH, HEIGHT = 12, 8


def blob(lat=10, lon=14, scale=(1., .6, .4)):
    """Vertex and face lists of a closed ellipsoid mesh with outward winding: 2 lon (lat - 1) faces."""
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
    """Vertices, outward faces and per-vertex texture coordinates of a box mesh (affine in the position)."""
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
          f'texcoord="{numbers(CRATE_UV)}"/>')

CAMERAS = f'''
  <body name="rig" pos="0 -7 2.5">
    <joint name="slide" type="slide" axis="1 0 0"/>
    <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/>
    <camera name="front" xyaxes="1 0 0 0 .35 1" fovy="50" resolution="{WIDTH} {HEIGHT}"/>
  </body>
  <camera name="top" pos=".3 -.2 8" xyaxes="1 0 0 0 1 0" fovy="60" resolution="{WIDTH} {HEIGHT}"/>
'''

SCENE = '''
  <geom name="floor" type="plane" size="6 6 .1"/>
  <geom name="ball" type="sphere" size=".5" pos="-2.2 0 1"/>
  <geom name="block" type="box" size=".3 .4 .5" pos="2.2 1 .5"/>
  <geom name="pill" type="capsule" size=".3 .4" pos="2.4 -1.2 1" euler="30 0 0"/>
  <geom name="lump" type="mesh" mesh="blob" pos="0 0 1"/>
  <geom name="painted" type="mesh" mesh="crate" pos="-1 -2.2 .8" euler="0 0 25"/>
  <body name="free" pos="1.2 -1.6 1.3" euler="20 -35 60">
    <freejoint/>
    <geom name="turned" type="mesh" mesh="blob"/>
  </body>
'''

SHEETS = '''
  <geom name="sheet" type="plane" size="3 3 .1" pos="0 0 1"/>
  <geom name="floor" type="plane" size="2 2 .1"/>
'''


def setup(body=SCENE, nenv=1, dtype=np.float64, settings=None):
    """Engine model, poses and scene; environment e slides the front camera and moves the free bodies by e steps.

    Returns ``(mjm, m, poses, scene)`` with ``poses`` a namespace of ``geom_xpos``, ``geom_xmat (nenv, ngeom, 3,
    3)``, ``cam_xpos`` and ``cam_xmat (nenv, ncam, 3, 3)`` in ``dtype``.
    """
    mjm = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset>{ASSETS}</asset><worldbody>{CAMERAS}{body}</worldbody></mujoco>')
    states = []
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        for joint in range(mjm.njnt):
            address = mjm.jnt_qposadr[joint]
            if mjm.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                state.qpos[address:address + 3] += (.2 * env, -.15 * env, .1 * env)
                turn = np.array([1., .1 * env, .2 * env, -.15 * env])
                state.qpos[address + 3:address + 7] = turn / np.linalg.norm(turn)
            elif mjm.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE:
                state.qpos[address] = .3 * env
        mujoco.mj_forward(mjm, state)
        states.append(state)

    def stack(name, shape):
        return np.stack([np.asarray(getattr(state, name), np.float64).reshape(shape) for state in states]).astype(dtype)

    poses = SimpleNamespace(geom_xpos=stack('geom_xpos', (mjm.ngeom, 3)),
                            geom_xmat=stack('geom_xmat', (mjm.ngeom, 3, 3)),
                            cam_xpos=stack('cam_xpos', (mjm.ncam, 3)),
                            cam_xmat=stack('cam_xmat', (mjm.ncam, 3, 3)))
    m = loader.put_model(mjm).cast(dtype)
    return mjm, m, poses, scene_host.scene(m, settings or PathTrace())


def gid(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def pixel_table(nenv, ncam):
    """``(nenv, ncam * H * W, 3)`` pixel centres ``(column, row, camera)``, camera-major then row-major."""
    column, row = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    centre = np.stack((column.reshape(-1), row.reshape(-1)), axis=-1)
    parts = [np.column_stack((centre, np.full(len(centre), camera))) for camera in range(ncam)]
    return np.broadcast_to(np.concatenate(parts), (nenv, ncam * len(centre), 3)).astype(np.float64)


def lens_rays(m, poses, samples, lenses=None):
    """``camera_lens.reference.rays`` at the ``(nenv, ncam * H * W, 2)`` sample points of the pixel table."""
    nenv, ncam = poses.cam_xpos.shape[:2]
    batch = SimpleNamespace(nenv=nenv, dtype=poses.cam_xpos.dtype, cam_xpos=poses.cam_xpos, cam_xmat=poses.cam_xmat)
    query = camera_lens.rays(m, batch, samples.reshape(nenv, ncam, -1, 2).astype(poses.cam_xpos.dtype), lenses)
    return (query.ray_pnt.reshape(nenv, -1, 3), query.ray_vec.reshape(nenv, -1, 3),
            query.valid.reshape(nenv, -1))


def camera_rays(m, poses, lenses=None, jitter=False, u=None):
    nenv, ncam = poses.cam_xpos.shape[:2]
    pixel = pixel_table(nenv, ncam)
    if u is None:
        u = np.full((*pixel.shape[:2], 4), .5, poses.cam_xpos.dtype)
    valid = np.ones(pixel.shape[:2], bool)
    return pixel, valid, u, reference.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat, lenses=lenses,
                                             jitter=jitter)


# Bindings and declaration


def test_bindings():
    assert CAMERA.reads == ('pixel', 'valid', 'u', 'cam_xpos', 'cam_xmat')
    assert CAMERA.writes == ('origin', 'direction', 'alive', 'throughput', 'radiance', 'pdf', 'delta', 'forward')
    assert INTERSECT.reads == ('prim_xpos', 'prim_xmat', 'mesh_xpos', 'mesh_xmat', 'origin', 'direction', 't_max',
                               'valid')
    assert INTERSECT.writes == ('t', 'geomid', 'normal', 'shading', 'uv', 'tangent')
    assert HIT.writes == ('position', 'found', 'wo', 'depth')
    assert SHADOW.reads == ('found', 'castshadow', 'pdf') and VISIBLE.reads == ('t', 'distance', 'castshadow')
    assert CUTOUT.writes == ('origin_out', 't_max_out', 'travelled_out')
    assert len(MERGE.reads) == 14 and len(MERGE.writes) == 6
    assert RESIDENT_TILES == 256
    assert OPERATOR.internal and OPERATOR.status == 'reference' and OPERATOR.problems() == ()
    assert OPERATOR.kernel[0] == 'build'


# Camera rays


@pytest.mark.parametrize('nenv', [1, 2])
def test_camera_equals_lens_rays_at_pixel_centres(nenv):
    _, m, poses, _ = setup(nenv=nenv)
    pixel, _, _, rays = camera_rays(m, poses)
    origin, direction, valid = lens_rays(m, poses, pixel[..., :2])
    np.testing.assert_array_equal(rays['alive'], valid)
    assert valid.mean() > .9
    np.testing.assert_allclose(rays['origin'], origin, atol=1e-12)
    np.testing.assert_allclose(rays['direction'], direction, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(rays['direction'][valid], axis=-1), 1., atol=1e-12)
    if nenv == 2:
        assert not np.allclose(rays['origin'][0], rays['origin'][1])


def test_camera_fisheye_lens_equals_lens_rays():
    _, m, poses, _ = setup(nenv=2)
    lenses = {1: Lens('fisheye', .8)}
    pixel, _, _, rays = camera_rays(m, poses, lenses=lenses)
    origin, direction, valid = lens_rays(m, poses, pixel[..., :2], lenses)
    np.testing.assert_array_equal(rays['alive'], valid)
    top = pixel[0, :, 2] == 1
    assert not valid[:, top].all() and valid[:, top].any()  # corners lie outside the image circle
    np.testing.assert_allclose(rays['origin'], origin, atol=1e-12)
    np.testing.assert_allclose(rays['direction'], direction, atol=1e-12)


def test_camera_jitter_samples_inside_the_pixel():
    _, m, poses, _ = setup(nenv=2)
    rng = np.random.default_rng(3)
    nenv, ncam = poses.cam_xpos.shape[:2]
    u = rng.random((nenv, ncam * WIDTH * HEIGHT, 4))
    pixel, _, _, rays = camera_rays(m, poses, jitter=True, u=u)
    origin, direction, valid = lens_rays(m, poses, pixel[..., :2] + u[..., :2] - .5)
    np.testing.assert_array_equal(rays['alive'], valid)
    np.testing.assert_allclose(rays['direction'], direction, atol=1e-12)
    np.testing.assert_allclose(rays['origin'], origin, atol=1e-12)
    _, _, _, centred = camera_rays(m, poses, jitter=True, u=np.full_like(u, .5))
    _, _, _, plain = camera_rays(m, poses, jitter=False, u=u)
    np.testing.assert_allclose(centred['direction'], plain['direction'], atol=1e-12)


def test_camera_takes_lenses_and_jitter_from_the_scene():
    settings = PathTrace(lenses={1: Lens('fisheye', .7)}, jitter=False)
    _, m, poses, scene = setup(nenv=2, settings=settings)
    pixel = pixel_table(2, 2)
    valid = np.ones(pixel.shape[:2], bool)
    u = np.random.default_rng(4).random((*pixel.shape[:2], 4))
    from_scene = reference.camera(scene, pixel, valid, u, poses.cam_xpos, poses.cam_xmat)
    from_model = reference.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat,
                                  lenses={1: Lens('fisheye', .7)}, jitter=False)
    for name in CAMERA.writes:
        np.testing.assert_array_equal(from_scene[name], from_model[name])


def test_camera_lane_rules():
    _, m, poses, _ = setup(nenv=2)
    pixel = pixel_table(2, 2).copy()
    valid = np.ones(pixel.shape[:2], bool)
    valid[0, :5] = False
    pixel[1, 7, 2] = 2          # no such camera
    pixel[1, 9, :2] = (-1, 3)   # off the sensor
    u = np.full((*pixel.shape[:2], 4), .5)
    rays = reference.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat, jitter=False)
    alive = rays['alive']
    assert not alive[0, :5].any() and not alive[1, 7] and not alive[1, 9]
    assert set(rays) == set(CAMERA.writes)
    np.testing.assert_array_equal(rays['delta'], alive)
    np.testing.assert_array_equal(rays['throughput'], np.where(alive[..., None], np.ones(3), 0.))
    assert not rays['radiance'].any() and not rays['pdf'].any()
    for name in ('origin', 'direction', 'forward'):
        assert not rays[name][~alive].any()
    camera = pixel[..., 2].astype(int)
    forward = -np.take_along_axis(poses.cam_xmat[..., :, 2], np.clip(camera, 0, 1)[..., None], axis=1)
    np.testing.assert_allclose(rays['forward'][alive], forward[alive], atol=1e-12)


def test_camera_keeps_float32():
    _, m, poses, _ = setup(dtype=np.float32)
    pixel, _, _, rays = camera_rays(m, poses, u=np.full((1, 2 * WIDTH * HEIGHT, 4), .5, np.float32))
    for name in ('origin', 'direction', 'throughput', 'radiance', 'pdf', 'forward'):
        assert rays[name].dtype == np.float32
    assert rays['alive'].dtype == np.bool_ and rays['delta'].dtype == np.bool_


# Intersection, hits, shadows


def random_rays(rng, nenv, nray):
    """Rays from a shell around the scene towards points near its centre."""
    start = rng.normal(size=(nenv, nray, 3))
    start = 7. * start / np.linalg.norm(start, axis=-1, keepdims=True) + np.array([0., 0., 1.5])
    target = rng.uniform((-2.5, -2.5, 0.), (2.5, 2.5, 2.), (nenv, nray, 3))
    vec = target - start
    return start, vec / np.linalg.norm(vec, axis=-1, keepdims=True)


def test_intersect_is_the_intersect_reference():
    _, _, poses, scene = setup(nenv=2)
    rng = np.random.default_rng(5)
    origin, vec = random_rays(rng, 2, 50)
    t_max = np.full((2, 50), MISS)
    valid = rng.random((2, 50)) < .9
    got = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, vec, t_max, valid)
    want = intersect_reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, vec, t_max, valid)
    assert isinstance(got, Hit)
    for field in Hit._fields:
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field))


def test_hit_from_camera_rays_and_intersections():
    _, m, poses, scene = setup(nenv=2)
    _, _, _, rays = camera_rays(m, poses)
    alive = rays['alive']
    found_hit = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, rays['origin'], rays['direction'],
                                    np.full(alive.shape, MISS), alive)
    result = reference.hit(rays['origin'], rays['direction'], found_hit.t, found_hit.geomid, alive, rays['forward'])
    found = result['found']
    np.testing.assert_array_equal(found, alive & (found_hit.geomid >= 0))
    assert found.mean() > .5
    t = np.where(found, found_hit.t, 0.)
    np.testing.assert_allclose(result['position'], np.where(found[..., None],
                                                            rays['origin'] + t[..., None] * rays['direction'], 0.))
    np.testing.assert_array_equal(result['wo'], np.where(alive[..., None], -rays['direction'], 0.))
    axial = t * np.sum(rays['direction'] * rays['forward'], axis=-1)
    np.testing.assert_allclose(result['depth'], np.where(found, axial, -1.))
    assert np.all(result['depth'][found] > 0)


def test_hit_on_a_known_plane():
    origin = np.array([[[0., 0., 3.], [0., 0., 3.], [1., 1., 1.]]])
    direction = np.array([[[0., 0., -1.], [.6, 0., -.8], [0., 0., 1.]]])
    t = np.array([[3., 3.75, MISS]])
    geomid = np.array([[0, 0, -1]])
    alive = np.array([[True, True, True]])
    forward = np.broadcast_to([0., 0., -1.], (1, 3, 3))
    result = reference.hit(origin, direction, t, geomid, alive, forward)
    np.testing.assert_allclose(result['position'], [[[0., 0., 0.], [2.25, 0., 0.], [0., 0., 0.]]], atol=1e-12)
    np.testing.assert_array_equal(result['found'], [[True, True, False]])
    np.testing.assert_allclose(result['depth'], [[3., 3., -1.]])


def test_shadow_and_visible_rules():
    found = np.array([[True, True, True, False, True]])
    castshadow = np.array([[True, False, True, True, True]])
    pdf = np.array([[.5, .5, 0., .5, np.nan]])
    np.testing.assert_array_equal(reference.shadow(found, castshadow, pdf), [[True, False, False, False, False]])
    t = np.array([[1., 5., MISS, 2., MISS]])
    distance = np.array([[2., 5., MISS, 1., 3.]])
    castshadow = np.array([[True, True, True, False, True]])
    np.testing.assert_array_equal(reference.visible(t, distance, castshadow), [[False, True, True, True, True]])


# Cutouts


def test_cutout_and_merge_measure_from_the_first_origin():
    """Cut the hit on the upper sheet: the re-traced hit is the floor at the distance from the first origin, a ray
    that leaves the scene after the cut misses, and a lane that is not cut keeps its hit."""
    mjm, _, poses, scene = setup(SHEETS)
    origin = np.array([[[0., 0., 5.], [2.5, 0., 5.], [.5, .5, 5.]]])
    direction = np.broadcast_to([0., 0., -1.], (1, 3, 3)).copy()
    valid = np.ones((1, 3), bool)
    first = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, direction, MISS, valid)
    sheet, floor = gid(mjm, 'sheet'), gid(mjm, 'floor')
    np.testing.assert_array_equal(first.geomid, [[sheet, sheet, sheet]])
    cut = np.array([[True, True, False]])
    zero = np.zeros((1, 3))
    step = reference.cutout_step(origin, direction, first.t, np.full((1, 3), MISS), zero, cut,
                                 epsilon=scene.epsilon)
    np.testing.assert_allclose(step['travelled_out'], [[4. + scene.epsilon, 4. + scene.epsilon, 0.]])
    np.testing.assert_array_equal(step['origin_out'][0, 2], origin[0, 2])
    again = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, step['origin_out'], direction,
                                step['t_max_out'], cut)
    merged = reference.merge(cut, first.t, first.geomid, first.normal, first.shading, first.uv, first.tangent,
                             step['travelled_out'], again.t, again.geomid, again.normal, again.shading, again.uv,
                             again.tangent)
    np.testing.assert_allclose(merged['t_out'][0, 0], 5., rtol=1e-12)
    assert merged['geomid_out'][0, 0] == floor
    assert merged['t_out'][0, 1] == MISS and merged['geomid_out'][0, 1] == -1
    assert merged['t_out'][0, 2] == first.t[0, 2] and merged['geomid_out'][0, 2] == sheet
    direct = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin[:, :1], direction[:, :1], MISS,
                                 np.ones((1, 1), bool))
    assert direct.geomid[0, 0] == sheet and merged['t_out'][0, 0] > direct.t[0, 0]
    np.testing.assert_allclose(merged['normal_out'][0, 0], [0., 0., 1.], atol=1e-12)


def test_merge_keeps_lanes_that_are_not_cut():
    rng = np.random.default_rng(6)
    shape = (2, 5)
    old = {'t': rng.random(shape), 'geomid': rng.integers(-1, 4, shape), 'normal': rng.random((*shape, 3)),
           'shading': rng.random((*shape, 3)), 'uv': rng.random((*shape, 2)), 'tangent': rng.random((*shape, 4))}
    new = {name: rng.random(value.shape) if value.dtype.kind == 'f' else rng.integers(-1, 4, shape)
           for name, value in old.items()}
    new['t'][0, 1] = MISS
    cut = rng.random(shape) < .5
    cut[0, 1] = True
    travelled = rng.random(shape)
    merged = reference.merge(cut, *(old[name] for name in ('t', 'geomid', 'normal', 'shading', 'uv', 'tangent')),
                             travelled, *(new[name] for name in ('t', 'geomid', 'normal', 'shading', 'uv',
                                                                 'tangent')))
    assert merged['geomid_out'].dtype == np.int32
    assert merged['t_out'][0, 1] == MISS
    hit = cut & (new['t'] < MISS)
    np.testing.assert_allclose(merged['t_out'][hit], (travelled + new['t'])[hit])
    np.testing.assert_array_equal(merged['t_out'][~cut], old['t'][~cut])
    for name in ('geomid', 'normal', 'shading', 'uv', 'tangent'):
        np.testing.assert_array_equal(merged[f'{name}_out'][~cut], old[name][~cut])
        np.testing.assert_array_equal(merged[f'{name}_out'][cut], new[name][cut])


def test_merge_takes_four_column_tangents():
    """Tangents carry the texture handedness in column 3; a merge copies it with the hit, and refuses width 3."""
    shape = (1, 2)
    zeros = {width: np.zeros((*shape, width)) for width in (2, 3)}
    old = np.array([[[1., 0., 0., 1.], [0., 1., 0., 1.]]])
    new = np.array([[[0., 1., 0., -1.], [1., 0., 0., -1.]]])
    cut = np.array([[True, False]])
    t, geomid = np.ones(shape), np.zeros(shape, np.int32)
    merged = reference.merge(cut, t, geomid, zeros[3], zeros[3], zeros[2], old, np.zeros(shape), t, geomid,
                             zeros[3], zeros[3], zeros[2], new)
    np.testing.assert_array_equal(merged['tangent_out'], [[new[0, 0], old[0, 1]]])
    with pytest.raises(ValueError, match='tangent'):
        reference.merge(cut, t, geomid, zeros[3], zeros[3], zeros[2], old[..., :3], np.zeros(shape), t, geomid,
                        zeros[3], zeros[3], zeros[2], new)


@pytest.mark.parametrize('call,error', [
    (lambda: reference.shadow(np.ones((1, 2)), np.ones((1, 2), bool), np.ones((1, 2))), TypeError),
    (lambda: reference.visible(np.ones((1, 2)), np.ones((1, 3)), np.ones((1, 2), bool)), ValueError),
    (lambda: reference.hit(np.ones((1, 2, 3)), np.ones((1, 2, 3)), np.ones((1, 2)), np.ones((1, 2)),
                           np.ones((1, 2), bool), np.ones((1, 2, 3))), TypeError),
    (lambda: reference.cutout_step(np.ones((1, 2, 3)), np.ones((1, 2, 3)), np.ones((1, 2)), np.ones((1, 2)),
                                   np.ones((1, 2)), np.ones((1, 2), bool), epsilon=-1.), ValueError),
    (lambda: reference.cutout_step(np.ones((1, 2, 3)), np.ones((1, 2, 3)), np.ones((1, 2)), np.ones((1, 2)),
                                   np.ones((1, 2)), np.ones((1, 2), bool), epsilon=True), TypeError),
    (lambda: reference.cutout_step(np.ones((1, 2, 3), np.int64), np.ones((1, 2, 3)), np.ones((1, 2)),
                                   np.ones((1, 2)), np.ones((1, 2)), np.ones((1, 2), bool), epsilon=0.), TypeError),
])
def test_rejects_bad_inputs(call, error):
    with pytest.raises(error):
        call()


def test_camera_rejects_bad_inputs():
    _, m, poses, _ = setup()
    pixel = pixel_table(1, 2)
    valid = np.ones(pixel.shape[:2], bool)
    u = np.zeros((*pixel.shape[:2], 4))
    with pytest.raises(ValueError):
        reference.camera(m, pixel[..., :2], valid, u, poses.cam_xpos, poses.cam_xmat)
    with pytest.raises(TypeError):
        reference.camera(m, pixel, valid.astype(float), u, poses.cam_xpos, poses.cam_xmat)
    with pytest.raises(ValueError):
        reference.camera(m, pixel, valid, u[..., :2], poses.cam_xpos, poses.cam_xmat)
    with pytest.raises(TypeError):
        reference.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat, jitter='yes')


# Kernels against references (NKI simulator)


def close_hits(want, got, direction):
    """Geom ids agree away from ties and grazing edges; distances, normals, uv and tangents agree where the geom
    and the face agree."""
    same = got.geomid == want.geomid
    assert (~same).sum() <= max(2, int(.01 * same.size))
    found = same & (want.geomid >= 0)
    np.testing.assert_allclose(got.t[found], want.t[found], rtol=1e-4)
    assert np.all(got.t[same & (want.geomid < 0)] == MISS)
    face = found & (got.face == want.face)
    assert face.sum() >= .98 * found.sum()
    for field in ('normal', 'shading', 'uv', 'tangent'):
        np.testing.assert_allclose(getattr(got, field)[face], getattr(want, field)[face], atol=1e-3)
    assert np.all(np.sum(got.normal[found] * direction[found], axis=-1) <= 1e-3)


@pytest.mark.simulator
@pytest.mark.parametrize('lenses,jitter', [(None, False), ({1: Lens('fisheye', .8)}, True)])
def test_kernel_camera_matches_reference(lenses, jitter):
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, m, poses, _ = setup(nenv=2, dtype=np.float32)
    pixel = pixel_table(2, 2).astype(np.float32)
    rng = np.random.default_rng(7)
    u = rng.random((*pixel.shape[:2], 4)).astype(np.float32)
    valid = rng.random(pixel.shape[:2]) < .9
    want = reference.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat, lenses=lenses, jitter=jitter)
    got = kernel.camera(m, pixel, valid, u, poses.cam_xpos, poses.cam_xmat, lenses=lenses, jitter=jitter)
    assert set(got) == set(want)
    np.testing.assert_array_equal(got['alive'], want['alive'])
    np.testing.assert_array_equal(got['delta'], want['delta'])
    for name in ('origin', 'direction', 'throughput', 'radiance', 'pdf', 'forward'):
        assert got[name].dtype == np.float32 and got[name].shape == want[name].shape
        np.testing.assert_allclose(got[name], want[name], atol=2e-5)


@pytest.mark.simulator
@pytest.mark.parametrize('chunk', [64, 2])
def test_kernel_intersect_matches_reference(chunk, monkeypatch):
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    monkeypatch.setattr(kernel, '_TILE_CHUNK', chunk)
    _, _, poses, scene = setup(nenv=2, dtype=np.float32)
    assert 2 * TILE < len(BLOB_FACE) and len(scene.tile_instance) > 4
    rng = np.random.default_rng(8)
    origin, vec = (value.astype(np.float32) for value in random_rays(rng, 2, 300))
    t_max = np.where(rng.random((2, 300)) < .3, rng.uniform(2., 12., (2, 300)), MISS).astype(np.float32)
    valid = rng.random((2, 300)) < .9
    want = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, vec, t_max, valid)
    got = kernel.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, vec, t_max, valid)
    for field in Hit._fields:
        assert getattr(got, field).dtype == getattr(want, field).dtype
        assert getattr(got, field).shape == getattr(want, field).shape
    assert np.all(got.geomid[~valid] == -1) and np.all(got.t[~valid] == MISS)
    close_hits(want, got, vec)


@pytest.mark.simulator
def test_kernel_intersect_textured_mesh_and_planes():
    """Rays onto the textured crate and the floor: uv and tangents of meshes and planes."""
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    mjm, _, poses, scene = setup(dtype=np.float32)
    rng = np.random.default_rng(9)
    centre = np.asarray(poses.geom_xpos, np.float64)[0, gid(mjm, 'painted')]
    w = rng.normal(size=(96, 3)) + np.array([0., 0., .8])
    w /= np.linalg.norm(w, axis=-1, keepdims=True)
    target = centre + rng.uniform(-.2, .2, size=(96, 3))
    target[64:] = rng.uniform((-4, 3, 0), (4, 5, 0), (32, 3))  # floor, away from the meshes
    origin = (target + 4. * w).astype(np.float32)[None]
    direction = (-w).astype(np.float32)[None]
    valid = np.ones((1, 96), bool)
    want = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, direction, MISS, valid)
    got = kernel.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, direction, MISS, valid)
    assert (want.geomid == gid(mjm, 'painted')).any() and (want.geomid == gid(mjm, 'floor')).any()
    assert np.abs(want.tangent).sum() > 0
    close_hits(want, got, direction)


def crate_rays(mjm, poses):
    """Rays straight down onto the painted crate's top face and straight up onto its bottom face (32 each), float32.

    About the outward winding normals the crate's texture coordinates are right-handed on the top face and mirrored
    on the bottom face. The upward rays start between the floor (z = 0) and the crate (bottom at z = .5).
    """
    centre = np.asarray(poses.geom_xpos, np.float64)[0, gid(mjm, 'painted')]
    offset = np.random.default_rng(11).uniform(-.15, .15, size=(32, 2))
    top = np.column_stack((centre[0] + offset[:, 0], centre[1] + offset[:, 1], np.full(32, 3.)))
    bottom = top.copy()
    bottom[:, 2] = .2
    origin = np.concatenate((top, bottom)).astype(np.float32)[None]
    direction = np.concatenate((np.tile((0., 0., -1.), (32, 1)), np.tile((0., 0., 1.), (32, 1))))
    return origin, direction.astype(np.float32)[None]


@pytest.mark.simulator
def test_kernel_intersect_carries_the_face_handedness():
    """The fused intersection's tangent column 3 equals the reference: +1 on the crate's top face, -1 on its
    mirrored bottom face, 0 on invalid lanes."""
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    mjm, _, poses, scene = setup(dtype=np.float32)
    origin, direction = crate_rays(mjm, poses)
    valid = np.ones((1, 64), bool)
    valid[0, -1] = False
    want = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, direction, MISS, valid)
    got = kernel.intersect(scene, poses.geom_xpos, poses.geom_xmat, origin, direction, MISS, valid)
    assert np.all(want.geomid[valid] == gid(mjm, 'painted'))
    np.testing.assert_array_equal(want.tangent[0, :32, 3], 1)
    np.testing.assert_array_equal(want.tangent[0, 32:-1, 3], -1)
    np.testing.assert_array_equal(got.face, want.face)
    np.testing.assert_array_equal(got.tangent[..., 3], want.tangent[..., 3])
    assert got.tangent[0, -1, 3] == 0
    close_hits(want, got, direction)


@pytest.mark.simulator
def test_face_table_holds_the_handedness():
    """The face attribute table has the face tangent in columns 18..20, its handedness in column 21 and the global
    face in column 22; a scene table of width 3 gives +1."""
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, _, _, scene = setup()
    assert (kernel._TANGENT, kernel._HANDEDNESS, kernel._INDEX, kernel._FACE_WIDTH) == (18, 21, 22, 23)
    tangent = np.asarray(scene.face_tangent, np.float64)
    seen = set()
    for table in range(len(np.asarray(scene.tile_face))):
        values = kernel._face_table(scene, table)
        faces = np.asarray(scene.tile_face)[table]
        real = faces >= 0
        assert values.shape == (len(faces), kernel._FACE_WIDTH)
        np.testing.assert_array_equal(values[real, kernel._INDEX], faces[real])
        np.testing.assert_allclose(values[real, kernel._TANGENT:kernel._TANGENT + 3], tangent[faces[real], :3],
                                   atol=1e-7)
        np.testing.assert_array_equal(values[real, kernel._HANDEDNESS], tangent[faces[real], 3])
        seen.update(values[real, kernel._HANDEDNESS].tolist())
        assert not values[~real, :kernel._INDEX].any()
    assert seen == {-1., 1.}
    narrow = dataclasses.replace(scene, face_tangent=np.asarray(scene.face_tangent)[:, :3])
    for table in range(len(np.asarray(scene.tile_face))):
        faces = np.asarray(scene.tile_face)[table]
        values = kernel._face_table(narrow, table)
        np.testing.assert_array_equal(values[faces >= 0, kernel._HANDEDNESS], 1)
        np.testing.assert_array_equal(values, np.where(np.arange(kernel._FACE_WIDTH) == kernel._HANDEDNESS,
                                                       values, kernel._face_table(scene, table)))


@pytest.mark.simulator
def test_kernel_elementwise_stages_match_references():
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    rng = np.random.default_rng(10)
    shape = (2, 200)

    def floats(*tail):
        return rng.normal(size=(*shape, *tail)).astype(np.float32)

    flags = [rng.random(shape) < .6 for _ in range(3)]
    t = np.where(rng.random(shape) < .2, MISS, rng.uniform(0., 9., shape)).astype(np.float32)
    geomid = np.where((rng.random(shape) < .2) | (t == MISS), -1, rng.integers(0, 6, shape))
    origin, direction, forward = floats(3), floats(3), floats(3)
    want = reference.hit(origin, direction, t, geomid, flags[0], forward)
    got = kernel.hit(origin, direction, t, geomid, flags[0], forward)
    np.testing.assert_array_equal(got['found'], want['found'])
    for name in ('position', 'wo', 'depth'):
        np.testing.assert_allclose(got[name], want[name], rtol=1e-5, atol=1e-5)
    pdf = np.where(rng.random(shape) < .3, 0., rng.random(shape)).astype(np.float32)
    np.testing.assert_array_equal(kernel.shadow(*flags[:2], pdf), reference.shadow(*flags[:2], pdf))
    distance = np.where(rng.random(shape) < .5, t, rng.uniform(0., 9., shape)).astype(np.float32)
    np.testing.assert_array_equal(kernel.visible(t, distance, flags[1]), reference.visible(t, distance, flags[1]))
    t_max = np.full(shape, MISS, np.float32)
    travelled = rng.uniform(0., 3., shape).astype(np.float32)
    hit_t = np.where(flags[2], rng.uniform(0., 9., shape), t).astype(np.float32)
    want = reference.cutout_step(origin, direction, hit_t, t_max, travelled, flags[2], epsilon=1e-3)
    got = kernel.cutout_step(origin, direction, hit_t, t_max, travelled, flags[2], epsilon=1e-3)
    for name in CUTOUT.writes:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-6, atol=1e-5)
    old = (t, geomid, floats(3), floats(3), floats(2), floats(4))
    new = (np.where(rng.random(shape) < .3, MISS, rng.uniform(0., 9., shape)).astype(np.float32),
           np.where(rng.random(shape) < .2, -1, rng.integers(0, 6, shape)), floats(3), floats(3), floats(2), floats(4))
    want = reference.merge(flags[2], *old, travelled, *new)
    got = kernel.merge(flags[2], *old, travelled, *new)
    np.testing.assert_array_equal(got['geomid_out'], want['geomid_out'])
    assert got['tangent_out'].shape == want['tangent_out'].shape == (*shape, 4)
    for name in MERGE.writes:
        np.testing.assert_allclose(got[name], want[name], rtol=1e-6, atol=1e-6)


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['camera', 'intersect', 'hit', 'shadow', 'visible', 'cutout', 'merge'])
def test_kernels_give_finite_outputs_on_zero_lanes(kind):
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, m, _, scene = setup(dtype=np.float32)
    built = kernel.build(kind, m if kind == 'camera' else scene, 2)
    outputs = built.simulate_batch(*(np.zeros(shape, np.float32) for shape in built.shapes))
    if not isinstance(outputs, (tuple, list)):
        outputs = (outputs,)
    values = dict(zip(built.output_names, (np.asarray(value) for value in outputs), strict=True))
    for name, value in values.items():
        assert np.all(np.isfinite(value)), name
    if kind == 'intersect':
        assert np.all(values['t'] == MISS) and np.all(values['geomid'] == -1) and np.all(values['face'] == -1)
        assert values['tangent'].shape[-1] == 4 and np.all(values['tangent'][..., 3] == 0)
    if kind == 'camera':
        assert not values['alive'].any()


@pytest.mark.simulator
def test_resident_tile_limit_and_build_checks(monkeypatch):
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, m, poses, scene = setup(dtype=np.float32)
    monkeypatch.setattr(kernel, 'RESIDENT_TILES', len(scene.tile_instance) - 1)
    with pytest.raises(ValueError, match='resident=False'):
        kernel.build('intersect', scene, 1)
    with pytest.raises(ValueError, match='resident=False'):
        kernel.intersect(scene, poses.geom_xpos, poses.geom_xmat, np.zeros((1, 1, 3), np.float32),
                         np.array([[[0., 0., -1.]]], np.float32), MISS, np.ones((1, 1), bool))
    monkeypatch.undo()
    with pytest.raises(ValueError, match='kind'):
        kernel.build('nothing', scene)
    with pytest.raises(ValueError, match='G'):
        kernel.build('hit', None, 0)
    with pytest.raises(TypeError):
        kernel.build('hit', None, 1, epsilon=1.)
    with pytest.raises(ValueError, match='epsilon'):
        kernel.build('cutout', None, 1)
    assert kernel.build('cutout', scene, 1) is kernel.build('cutout', None, 1, epsilon=scene.epsilon)
    assert kernel.build('intersect', scene, 1) is kernel.build('intersect', scene, 1)
    assert kernel.build('camera', scene, 1).output_names == CAMERA.writes
    assert kernel.build('intersect', scene, 1).output_names == (*INTERSECT.writes, 'face')
    with pytest.raises(TypeError, match='float32'):
        kernel.shadow(np.ones((1, 2), bool), np.ones((1, 2), bool), np.ones((1, 2)))


@pytest.mark.simulator
def test_pose_tables_follow_the_scene_order():
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, _, poses, scene = setup(nenv=2)
    tables = kernel.pose_tables(scene, poses.geom_xpos, poses.geom_xmat)
    rows = [int(geom) for _, ids in scene.primitives for geom in ids]
    np.testing.assert_array_equal(tables['prim_xpos'], poses.geom_xpos[:, rows])
    np.testing.assert_array_equal(tables['prim_xmat'], poses.geom_xmat[:, rows].reshape(2, len(rows), 9))
    np.testing.assert_array_equal(tables['mesh_xpos'], poses.geom_xpos[:, scene.mesh_geoms])
    _, _, poses, scene = setup(SHEETS)
    tables = kernel.pose_tables(scene, poses.geom_xpos, poses.geom_xmat)
    assert tables['mesh_xpos'].shape == (1, 1, 3) and not tables['mesh_xmat'].any()


@pytest.mark.simulator
def test_residency_chain_matches_the_references():
    """Camera rays, intersection and hit setup run through a simulator ``Residency`` in the lane layout, with the
    per-environment tables laid out by ``Lanes.tables``; the depth equals the reference chain."""
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency
    from neuron_sim.render.pathtrace.pathtrace_wavefront import kernel
    _, m, poses, scene = setup(nenv=2, dtype=np.float32)
    nenv, ncam = poses.cam_xpos.shape[:2]
    pixel = pixel_table(nenv, ncam).astype(np.float32)
    count = pixel.shape[1]
    u = np.full((nenv, count, 4), .5, np.float32)
    lanes = Lanes(nenv, count, 1)
    store = Residency('sim')
    store.put('pixel', lanes.pack(pixel))
    store.put('valid', lanes.valid())
    store.put('u', lanes.pack(u))
    store.put('cam_xpos', lanes.tables(poses.cam_xpos, 1))
    store.put('cam_xmat', lanes.tables(poses.cam_xmat.reshape(nenv, ncam, 9), 1))
    for name, table in kernel.pose_tables(scene, poses.geom_xpos, poses.geom_xmat).items():
        store.put(name, lanes.tables(table, 1))
    store.put('t_max', lanes.pack(np.full((nenv, count), MISS, np.float32)))
    camera = kernel.build('camera', m, 1, jitter=False)
    store.run(camera, {port: port for port in CAMERA.reads}, {port: port for port in CAMERA.writes})
    trace = kernel.build('intersect', scene, 1)
    store.run(trace, {**{port: port for port in INTERSECT.reads[:7]}, 'valid': 'alive'},
              {port: port for port in INTERSECT.writes})
    setup_hits = kernel.build('hit', None, 1)
    store.run(setup_hits, {port: port for port in HIT.reads}, {'found': 'found', 'depth': 'depth'})
    depth = lanes.unpack(store.get('depth'))
    geomid = np.rint(lanes.unpack(store.get('geomid'))).astype(np.int32)

    rays = reference.camera(m, pixel, np.ones((nenv, count), bool), u, poses.cam_xpos, poses.cam_xmat, jitter=False)
    hits = reference.intersect(scene, poses.geom_xpos, poses.geom_xmat, rays['origin'], rays['direction'], MISS,
                               rays['alive'])
    want = reference.hit(rays['origin'], rays['direction'], hits.t, hits.geomid, rays['alive'], rays['forward'])
    same = geomid == hits.geomid
    assert same.mean() > .98
    np.testing.assert_allclose(depth[same], want['depth'][same], rtol=1e-4, atol=1e-4)
    assert store.launches == 3 * lanes.batches
