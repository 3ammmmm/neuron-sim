"""Light sampling of the path tracer: point, spot and directional lights; sphere, rectangle and box emitters (samples
lie on the emitter, the sample pdf equals light_pdf at the sampled point, Monte Carlo solid angles); one-sided
rectangles; the shadow-ray origin and length; the light choice; argument checks; suns (cone samples, the pdf over
the cone, the irradiance on a plane); the environment (samples follow its table in the frame of the light axes);
the light of escaping rays (background, environment, suns and their multiple importance weights); and the kernels
against the reference in the NKI simulator.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_environment import reference as env_reference
from neuron_sim.render.pathtrace.pathtrace_light_sample import reference as ls
from neuron_sim.render.pathtrace.pathtrace_light_sample.static import BINDING, MISS_LIGHT, PDF, LightSample
from neuron_sim.render.pathtrace.pathtrace_math.reference import power_heuristic
from neuron_sim.render.pathtrace.pathtrace_scene import host
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    BOX, DIRECTIONAL, ENVIRONMENT, MISS, POINT, RECT, SPHERE, SPOT, PathEnvironment, PathImage, PathLight,
    PathTrace,
)
from neuron_sim.render.pathtrace.pathtrace_scene.static import SUN as SUN_KIND
from neuron_sim.runtime import loader

CAMERA = '<camera name="eye" pos="0 -6 1" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'
ASSETS = '<asset><material name="glow" rgba="1 .5 .25 1" emission="4"/></asset>'
LAMP_XML = '<light name="lamp" type="point" pos="-3 0 3" diffuse=".5 .6 .7"/>'
SPOT_XML = ('<light name="spot" type="spot" pos="3 0 3" dir="0 0 -1" cutoff="30" exponent="2" diffuse="1 1 1" '
            'castshadow="false"/>')
SUN_XML = '<light name="sun" type="directional" dir="0 0 -1" diffuse=".2 .3 .4"/>'
BALL_XML = '<geom name="ball" type="sphere" size=".25" pos="0 0 2" material="glow"/>'
PANEL_XML = '<geom name="panel" type="plane" size=".5 .25 .1" pos="1 0 2" zaxis="0 .3 -1" material="glow"/>'
BLOCK_XML = '<geom name="block" type="box" size=".1 .2 .3" pos="-1 0 2" euler="10 20 30" material="glow"/>'
BODY = LAMP_XML + SPOT_XML + SUN_XML + BALL_XML + PANEL_XML + BLOCK_XML

# Light indices in BODY: model lights by id, then emitters by geom id.
LAMP, SPOTLIGHT, SUN, BALL, PANEL, BLOCK = range(6)
NLIGHT = 6

# Shading points outside every emitter, on the emitting side of the panel.
EMITTER_POINTS = {
    BALL: [(.2, .1, .5), (-.3, .2, 1.), (.1, -.6, 2.3)],
    PANEL: [(1.2, .1, .5), (.7, -.4, 1.2), (1., 0., 1.5)],
    BLOCK: [(-.7, .15, .9), (-1.5, -.4, 2.2), (-1., .8, 1.4)],
}


def setup(body=BODY, settings=None):
    """Model, scene and light frames ``(light_pos (1, N, 3), light_axes (1, N, 3, 3))`` of one environment."""
    mjm = mujoco.MjModel.from_xml_string(f'<mujoco>{ASSETS}<worldbody>{CAMERA}{body}</worldbody></mujoco>')
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    scene = host.scene(loader.put_model(mjm), settings)
    frames = host.light_frames(scene, mjd.geom_xpos[None], mjd.geom_xmat[None], mjd.light_xpos[None],
                               mjd.light_xdir[None])
    return scene, frames


def rotation_z(degrees):
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def two_envs(frames, rotation, offset):
    """Frames of two environments: the given one, and the same scene moved rigidly by ``rotation``, ``offset``."""
    pos, axes = frames
    moved_pos = pos[0] @ rotation.T + offset
    moved_axes = rotation @ axes[0]
    return np.stack([pos[0], moved_pos]), np.stack([axes[0], moved_axes])


def sample(scene, frames, position, normal, u, valid=None):
    """``light_sample`` of one environment for rays given as ``(nray, ...)`` arrays."""
    position = np.asarray(position, dtype=np.float64).reshape(1, -1, 3)
    normal = np.ascontiguousarray(np.broadcast_to(np.asarray(normal, dtype=np.float64), position.shape))
    u = np.asarray(u, dtype=np.float64).reshape(1, -1, 4)
    valid = np.ones(position.shape[:2], dtype=bool) if valid is None else np.asarray(valid).reshape(1, -1)
    return ls.light_sample(scene, *frames, position, normal, u, valid)


def pick(light, count=NLIGHT):
    """The first uniform that chooses light ``light``."""
    return (light + .5) / count


def draws(rng, count, light, nlight=NLIGHT):
    u = rng.random((count, 4))
    u[:, 0] = pick(light, nlight)
    return u


def shadow_reach(scene, s):
    """Distance from the shadow ray's origin to the light surface along it: ``distance + 2 epsilon``, ``(..., 1)``."""
    return s.distance[..., None] + 2 * scene.epsilon


def light_frame(frames, light, env=0):
    return frames[0][env, light], frames[1][env, light]


def surface_normal(light, local, rotation, size, point, center):
    """Outward normal at a point of an emitter given in its local frame."""
    if light == BALL:
        normal = point - center
        return normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    if light == PANEL:
        return np.broadcast_to(rotation[:, 2], point.shape)
    axis = np.argmax(np.abs(local) / size, axis=-1)
    sign = np.sign(np.take_along_axis(local, axis[:, None], axis=-1))
    return sign * rotation[:, axis].T


def grid_solid_angle(x, center, rotation, size, faces, grid=400):
    """Solid angle of the given faces ``(axis, sign)`` of a box with half sizes ``size`` seen from ``x``.

    Midpoint rule over each face of ``cos / r^2``, counting only the side the face emits toward.
    """
    t = ((np.arange(grid) + .5) / grid) * 2 - 1
    a, b = np.meshgrid(t, t, indexing='ij')
    total = 0.
    for axis, sign in faces:
        first, second = (k for k in range(3) if k != axis)
        local = np.zeros((grid, grid, 3))
        local[..., axis] = sign * size[axis]
        local[..., first] = a * size[first]
        local[..., second] = b * size[second]
        points = center + local @ rotation.T
        normal = sign * rotation[:, axis]
        v = x - points
        r2 = np.sum(v * v, axis=-1)
        cos = (v @ normal) / np.sqrt(r2)
        total += np.sum(np.maximum(cos, 0.) / r2) * (4 * size[first] * size[second] / grid**2)
    return total


def solid_angle(scene, frames, light, x):
    center, rotation = light_frame(frames, light)
    size = np.asarray(scene.lights.size[light], dtype=np.float64)
    if light == BALL:
        dc = np.linalg.norm(center - x)
        return 2 * np.pi * (1 - np.sqrt(1 - size[0]**2 / dc**2))
    if light == PANEL:
        return grid_solid_angle(x, center, rotation, size, [(2, 1.)])
    return grid_solid_angle(x, center, rotation, size, [(axis, sign) for axis in range(3) for sign in (1., -1.)])


# Scene and binding


def test_light_list_and_binding():
    scene, frames = setup()
    np.testing.assert_array_equal(scene.lights.kind, [POINT, SPOT, DIRECTIONAL, SPHERE, RECT, BOX])
    assert frames[0].shape == (1, NLIGHT, 3) and frames[1].shape == (1, NLIGHT, 3, 3)
    assert LightSample._fields == BINDING.writes
    assert PDF.writes == ('pdf',)


# Delta lights


def test_point_light():
    scene, frames = setup()
    x = np.array([[.3, -.2, 0.], [-2.5, 1., -.5]])
    n = np.array([[0., 0., 1.], [0., 0., 1.]])
    u = np.array([[pick(LAMP), .3, .7, .1], [pick(LAMP), .9, .2, .6]])
    s = sample(scene, frames, x, n, u)
    c = frames[0][0, LAMP]
    d = c - x
    r = np.linalg.norm(d, axis=-1)
    np.testing.assert_allclose(s.direction[0], d / r[:, None], rtol=1e-10)
    np.testing.assert_allclose(s.radiance[0], scene.lights.color[LAMP] / r[:, None]**2, rtol=1e-10)
    np.testing.assert_allclose(s.pdf[0], 1 / NLIGHT, rtol=1e-12)
    np.testing.assert_allclose(s.distance[0], r - 2 * scene.epsilon, rtol=1e-10)
    np.testing.assert_allclose(s.origin[0], x + scene.epsilon * n, rtol=1e-12, atol=1e-15)
    assert s.delta.all() and s.castshadow.all()


def test_spot_cone():
    scene, frames = setup()
    x = np.array([[3., .5, 0.], [3.4, -.3, .5], [6.5, 0., 0.], [3., 3., 2.9]])
    u = np.tile([pick(SPOTLIGHT), .5, .5, .5], (len(x), 1))
    s = sample(scene, frames, x, (0., 0., 1.), u)
    c = frames[0][0, SPOTLIGHT]
    axis = frames[1][0, SPOTLIGHT][:, 2]
    np.testing.assert_allclose(axis, [0, 0, -1], atol=1e-12)
    d = c - x
    r = np.linalg.norm(d, axis=-1)
    cos = (x - c) @ axis / r
    inside = cos >= np.cos(np.radians(30))
    np.testing.assert_array_equal(inside, [True, True, False, False])
    expected = scene.lights.color[SPOTLIGHT] * (cos**2 / r**2)[:, None]
    np.testing.assert_allclose(s.radiance[0, inside], expected[inside], rtol=1e-10)
    np.testing.assert_allclose(s.pdf[0, inside], 1 / NLIGHT)
    np.testing.assert_array_equal(s.radiance[0, ~inside], 0)
    np.testing.assert_array_equal(s.pdf[0, ~inside], 0)
    np.testing.assert_allclose(s.direction[0], d / r[:, None], rtol=1e-10)
    assert s.delta.all() and not s.castshadow.any()


def test_directional_light():
    scene, frames = setup()
    x = np.array([[0., 0., 0.], [5., -3., 1.]])
    n = np.array([[0., 1., 0.], [0., 0., -1.]])
    u = np.tile([pick(SUN), .1, .2, .3], (2, 1))
    s = sample(scene, frames, x, n, u)
    np.testing.assert_allclose(s.direction[0], [[0, 0, 1], [0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(s.radiance[0], np.tile(scene.lights.color[SUN], (2, 1)), rtol=1e-12)
    np.testing.assert_allclose(s.pdf[0], 1 / NLIGHT)
    np.testing.assert_array_equal(s.distance[0], MISS)
    assert s.delta.all() and s.castshadow.all()
    # Normal (0, 1, 0) is perpendicular to the light: sign(0) = +1; normal (0, 0, -1) faces away from it.
    np.testing.assert_allclose(s.origin[0], x + scene.epsilon * np.array([[0, 1, 0], [0, 0, 1]]), atol=1e-15)


# Emitters


@pytest.mark.parametrize('light', [BALL, PANEL, BLOCK])
def test_samples_lie_on_emitter(light):
    scene, frames = setup()
    rng = np.random.default_rng(light)
    center, rotation = light_frame(frames, light)
    size = np.asarray(scene.lights.size[light], dtype=np.float64)
    for x in EMITTER_POINTS[light]:
        x = np.asarray(x)
        s = sample(scene, frames, np.tile(x, (500, 1)), (0., 0., 1.), draws(rng, 500, light))
        assert not s.delta.any() and s.castshadow.all()
        # The shadow ray, from its origin (epsilon off the surface at x), meets the light at distance + 2 epsilon.
        point = s.origin[0] + shadow_reach(scene, s)[0] * s.direction[0]
        local = (point - center) @ rotation
        if light == BALL:
            np.testing.assert_allclose(np.linalg.norm(point - center, axis=-1), size[0], rtol=1e-8)
            assert (s.pdf > 0).all()
            np.testing.assert_allclose(s.radiance[0], np.tile(scene.lights.color[light], (500, 1)), rtol=1e-12)
        elif light == PANEL:
            np.testing.assert_allclose(local[:, 2], 0, atol=1e-9)
            assert (np.abs(local[:, :2]) <= size[:2] + 1e-9).all()
            assert (s.pdf > 0).all()
        else:
            # Only the faces turned toward x cast a shadow ray; a sample on a back face has radiance and pdf 0 and
            # no shadow length to check.
            facing = s.pdf[0] > 0
            assert facing.any() and (~facing).any()
            assert (np.abs(local[facing]) <= size + 1e-9).all()
            np.testing.assert_allclose(np.max(np.abs(local[facing]) / size, axis=-1), 1, rtol=1e-8)
            np.testing.assert_array_equal(s.radiance[0, ~facing], 0)


@pytest.mark.parametrize('light', [BALL, PANEL, BLOCK])
def test_sample_pdf_equals_light_pdf(light):
    scene, frames = setup()
    rng = np.random.default_rng(10 + light)
    center, rotation = light_frame(frames, light)
    size = np.asarray(scene.lights.size[light], dtype=np.float64)
    for x in EMITTER_POINTS[light]:
        x = np.asarray(x)
        count = 400
        s = sample(scene, frames, np.tile(x, (count, 1)), (0., 0., 1.), draws(rng, count, light))
        point = s.origin[0] + shadow_reach(scene, s)[0] * s.direction[0]
        local = (point - center) @ rotation
        normal = surface_normal(light, local, rotation, size, point, center)
        if light != BALL:
            # The point the sample aimed at from x: the same ray from x meets the same light plane there (the
            # shadow ray starts epsilon off the surface, so it meets the plane a little to the side).
            with np.errstate(divide='ignore', invalid='ignore'):
                reach = np.sum((point - x) * normal, axis=-1) / np.sum(s.direction[0] * normal, axis=-1)
            point = x + reach[:, None] * s.direction[0]
        pdf = ls.light_pdf(scene, *frames, np.tile(x, (1, count, 1)), point[None], np.ascontiguousarray(normal)[None],
                           np.full((1, count), light), np.ones((1, count), dtype=bool))
        used = s.pdf[0] > 0
        assert used.any()
        np.testing.assert_allclose(pdf[0, used], s.pdf[0, used], rtol=1e-5)


@pytest.mark.parametrize('light', [BALL, PANEL, BLOCK])
def test_monte_carlo_solid_angle(light):
    scene, frames = setup()
    rng = np.random.default_rng(20 + light)
    count = 200_000
    for x in EMITTER_POINTS[light][:2]:
        x = np.asarray(x)
        s = sample(scene, frames, np.tile(x, (count, 1)), (0., 0., 1.), draws(rng, count, light))
        pdf = s.pdf[0]
        estimate = np.mean(np.where(pdf > 0, (1 / NLIGHT) / np.where(pdf > 0, pdf, 1.), 0.))
        expected = solid_angle(scene, frames, light, x)
        assert expected > 0
        assert abs(estimate / expected - 1) < .02, (estimate, expected)


def test_rect_is_one_sided():
    scene, frames = setup()
    rng = np.random.default_rng(4)
    center, rotation = light_frame(frames, PANEL)
    behind = center + rotation[:, 2] * -1.
    s = sample(scene, frames, np.tile(behind, (200, 1)), (0., 0., 1.), draws(rng, 200, PANEL))
    np.testing.assert_array_equal(s.pdf, 0)
    np.testing.assert_array_equal(s.radiance, 0)
    pdf = ls.light_pdf(scene, *frames, behind[None, None], center[None, None], rotation[:, 2][None, None],
                       np.array([[PANEL]]), np.ones((1, 1), dtype=bool))
    np.testing.assert_array_equal(pdf, 0)
    front = center + rotation[:, 2]
    pdf = ls.light_pdf(scene, *frames, front[None, None], center[None, None], rotation[:, 2][None, None],
                       np.array([[PANEL]]), np.ones((1, 1), dtype=bool))
    expected = (1 / NLIGHT) * 1. / (1. * scene.lights.area[PANEL])
    np.testing.assert_allclose(pdf, [[expected]], rtol=1e-10)


def test_box_pdf_uses_both_sides():
    scene, frames = setup()
    center, rotation = light_frame(frames, BLOCK)
    size = np.asarray(scene.lights.size[BLOCK], dtype=np.float64)
    hit = center + rotation[:, 2] * size[2]
    origin = hit + 2 * rotation[:, 2] + .3 * rotation[:, 0]
    pdfs = [ls.light_pdf(scene, *frames, origin[None, None], hit[None, None], sign * rotation[:, 2][None, None],
                         np.array([[BLOCK]]), np.ones((1, 1), dtype=bool))[0, 0] for sign in (1., -1.)]
    assert pdfs[0] > 0
    np.testing.assert_allclose(pdfs[1], pdfs[0], rtol=1e-12)
    r = np.linalg.norm(origin - hit)
    cos = (origin - hit) @ rotation[:, 2] / r
    np.testing.assert_allclose(pdfs[0], (1 / NLIGHT) * r**2 / (cos * scene.lights.area[BLOCK]), rtol=1e-10)


def test_inside_sphere_is_zero():
    scene, frames = setup()
    center = frames[0][0, BALL]
    x = np.array([center, center + [.1, 0, 0]])
    s = sample(scene, frames, x, (0., 0., 1.), np.tile([pick(BALL), .3, .4, .5], (2, 1)))
    np.testing.assert_array_equal(s.pdf, 0)
    np.testing.assert_array_equal(s.radiance, 0)
    pdf = ls.light_pdf(scene, *frames, x[None], np.tile(center + [0, 0, .25], (1, 2, 1)),
                       np.tile([0., 0., 1.], (1, 2, 1)), np.full((1, 2), BALL), np.ones((1, 2), dtype=bool))
    np.testing.assert_array_equal(pdf, 0)


def test_light_pdf_of_delta_lights_and_misses_is_zero():
    scene, frames = setup()
    rng = np.random.default_rng(5)
    origin = rng.normal(size=(1, 5, 3))
    position = rng.normal(size=(1, 5, 3)) + [0, 0, 3]
    normal = np.tile([0., 0., -1.], (1, 5, 1))
    light = np.array([[LAMP, SPOTLIGHT, SUN, -1, BALL]])
    valid = np.array([[True, True, True, True, False]])
    pdf = ls.light_pdf(scene, *frames, origin, position, normal, light, valid)
    np.testing.assert_array_equal(pdf, 0)


# Shadow rays, choice, environments


def test_shadow_origin_on_light_side():
    scene, frames = setup()
    rng = np.random.default_rng(6)
    count = 600
    x = rng.uniform([-2.5, -1, -1], [2.5, 1, 1], size=(count, 3))
    n = rng.normal(size=(count, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    s = sample(scene, frames, x, n, rng.random((count, 4)))
    step = s.origin[0] - x
    np.testing.assert_allclose(np.linalg.norm(step, axis=-1), scene.epsilon, rtol=1e-8)
    assert (np.sum(step * s.direction[0], axis=-1) >= 0).all()
    np.testing.assert_allclose(np.abs(np.sum(step * n, axis=-1)), scene.epsilon, rtol=1e-8)
    assert (s.distance[0] >= 0).all()


def test_shadow_distance_is_never_negative():
    scene, frames = setup()
    c = frames[0][0, LAMP]
    x = c + [0., 0., scene.epsilon * .5]
    s = sample(scene, frames, x[None], (0., 0., 1.), [[pick(LAMP), .5, .5, .5]])
    assert s.distance[0, 0] == 0
    np.testing.assert_allclose(s.direction[0, 0], [0, 0, -1], atol=1e-12)


def test_light_choice():
    scene, frames = setup()
    x = np.tile([.4, -.3, .2], (8, 1))
    last = np.nextafter(np.float32(1), np.float32(0))
    u0 = np.array([0., 1 / 6 - 1e-6, 1 / 6 + 1e-6, .5, 4 / 6 + 1e-6, last, .99, .3], dtype=np.float32)
    expected = np.array([LAMP, LAMP, SPOTLIGHT, BALL, PANEL, BLOCK, BLOCK, SPOTLIGHT])
    np.testing.assert_array_equal(ls._choice(u0, NLIGHT), expected)
    u = np.stack([u0, np.full(8, .3), np.full(8, .6), np.full(8, .2)], axis=-1)
    s = sample(scene, frames, x, (0., 0., 1.), u)
    chosen = sample(scene, frames, x, (0., 0., 1.), np.column_stack([pick(expected), u[:, 1:]]))
    for got, want in zip(s, chosen, strict=True):
        np.testing.assert_array_equal(got, want)


def test_environments_use_their_frames():
    scene, frames = setup()
    rotation, offset = rotation_z(40), np.array([.3, -.2, .1])
    both = two_envs(frames, rotation, offset)
    rng = np.random.default_rng(7)
    count = 300
    x = rng.uniform([-2.5, -1, -1], [2.5, 1, 1], size=(count, 3))
    n = np.tile([0., 0., 1.], (count, 1))
    u = rng.random((count, 4))
    position = np.stack([x, x @ rotation.T + offset])
    s = ls.light_sample(scene, *both, position, np.stack([n, n]), np.stack([u, u]), np.ones((2, count), dtype=bool))
    np.testing.assert_allclose(s.pdf[1], s.pdf[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(s.radiance[1], s.radiance[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(s.delta[1], s.delta[0])
    # The cone frame of a sphere is not carried along by the rotation, so its samples differ (same distribution).
    same = ls._choice(u[:, 0], NLIGHT) != BALL
    np.testing.assert_allclose(s.direction[1][same], s.direction[0][same] @ rotation.T, atol=1e-9)
    finite = same & (s.distance[0] < MISS)
    np.testing.assert_allclose(s.distance[1][finite], s.distance[0][finite], rtol=1e-9, atol=1e-12)


def test_invalid_lanes():
    scene, frames = setup()
    rng = np.random.default_rng(8)
    x = rng.normal(size=(4, 3))
    u = rng.random((4, 4))
    valid = np.array([True, False, True, False])
    s = sample(scene, frames, x, (0., 0., 1.), u, valid)
    off = ~valid
    np.testing.assert_array_equal(s.origin[0, off], 0)
    np.testing.assert_array_equal(s.direction[0, off], 0)
    np.testing.assert_array_equal(s.radiance[0, off], 0)
    np.testing.assert_array_equal(s.pdf[0, off], 0)
    np.testing.assert_array_equal(s.distance[0, off], MISS)
    assert not s.delta[0, off].any() and not s.castshadow[0, off].any()
    assert (np.linalg.norm(s.direction[0, valid], axis=-1) > .99).all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dtype(dtype):
    scene, frames = setup()
    rng = np.random.default_rng(9)
    pos, axes = (frame.astype(dtype) for frame in frames)
    x = rng.normal(size=(1, 7, 3)).astype(dtype)
    n = np.tile(np.array([0, 0, 1], dtype=dtype), (1, 7, 1))
    u = rng.random((1, 7, 4)).astype(np.float32)
    valid = np.ones((1, 7), dtype=bool)
    s = ls.light_sample(scene, pos, axes, x, n, u, valid)
    for name in ('origin', 'direction', 'distance', 'radiance', 'pdf'):
        assert getattr(s, name).dtype == dtype
    assert s.delta.dtype == bool and s.castshadow.dtype == bool
    assert s.origin.shape == (1, 7, 3) and s.distance.shape == (1, 7) and s.radiance.shape == (1, 7, 3)
    pdf = ls.light_pdf(scene, pos, axes, x, x + 1, n, np.full((1, 7), BALL), valid)
    assert pdf.dtype == dtype and pdf.shape == (1, 7)


def test_checks():
    scene, frames = setup()
    x = np.zeros((1, 2, 3))
    u = np.zeros((1, 2, 4))
    valid = np.ones((1, 2), dtype=bool)
    empty, empty_frames = setup('<geom type="sphere" size=".1"/>')
    with pytest.raises(ValueError, match='at least one light'):
        ls.light_sample(empty, *empty_frames, x, x, u, valid)
    with pytest.raises(ValueError, match='at least one light'):
        ls.light_pdf(empty, *empty_frames, x, x, x, np.zeros((1, 2), dtype=np.int32), valid)
    with pytest.raises(ValueError, match='light_pos'):
        ls.light_sample(scene, frames[0][:, :2], frames[1], x, x, u, valid)
    with pytest.raises(ValueError, match='u must have shape'):
        ls.light_sample(scene, *frames, x, x, u[..., :3], valid)
    with pytest.raises(TypeError, match='valid'):
        ls.light_sample(scene, *frames, x, x, u, valid.astype(int))
    with pytest.raises(TypeError, match='position'):
        ls.light_sample(scene, *frames, x.astype(int), x, u, valid)
    with pytest.raises(ValueError, match='light indices'):
        ls.light_pdf(scene, *frames, x, x, x, np.array([[0, NLIGHT]]), valid)
    with pytest.raises(TypeError, match='light'):
        ls.light_pdf(scene, *frames, x, x, x, np.zeros((1, 2)), valid)
    # An out-of-range index on an invalid lane is ignored.
    pdf = ls.light_pdf(scene, *frames, x, x, x, np.array([[0, 99]]), np.array([[True, False]]))
    np.testing.assert_array_equal(pdf, 0)


# Kernel against the reference (NKI simulator)


BODIES = {
    'all': BODY,
    'point': LAMP_XML,
    'spot': SPOT_XML + SUN_XML,
    'sphere': BALL_XML,
    'rect': PANEL_XML,
    'surfaces': PANEL_XML + BLOCK_XML,
}


def _batch(body, seed, nray=150):
    """A float32 batch over two environments: frames, shading points, normals, uniforms and lane masks."""
    scene, frames = setup(body)
    rotation, offset = rotation_z(40), np.array([.3, -.2, .1])
    pos, axes = (frame.astype(np.float32) for frame in two_envs(frames, rotation, offset))
    rng = np.random.default_rng(seed)
    x = rng.uniform([-2.5, -1, -1], [2.5, 1, 1.2], size=(nray, 3))
    position = np.stack([x, x @ rotation.T + offset]).astype(np.float32)
    normal = rng.normal(size=(2, nray, 3))
    normal = (normal / np.linalg.norm(normal, axis=-1, keepdims=True)).astype(np.float32)
    u = rng.random((2, nray, 4)).astype(np.float32)
    valid = rng.random((2, nray)) < .9
    return scene, pos, axes, position, normal, u, valid, rng


@pytest.mark.simulator
@pytest.mark.parametrize('body', sorted(BODIES))
def test_kernel_light_sample_matches_reference(body):
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, position, normal, u, valid, _ = _batch(BODIES[body], seed=11)
    want = ls.light_sample(scene, pos, axes, position, normal, u, valid)
    got = kernel.light_sample(scene, pos, axes, position, normal, u, valid)
    assert isinstance(got, LightSample)
    np.testing.assert_array_equal(got.delta, want.delta)
    np.testing.assert_array_equal(got.castshadow, want.castshadow)
    np.testing.assert_array_equal(got.distance == MISS, want.distance == MISS)
    finite = want.distance < MISS
    np.testing.assert_allclose(got.distance[finite], want.distance[finite], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(got.direction, want.direction, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(got.origin, want.origin, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(got.radiance, want.radiance, rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(got.pdf, want.pdf, rtol=1e-3, atol=1e-6)
    for name in BINDING.writes:
        assert getattr(got, name).dtype == getattr(want, name).dtype


@pytest.mark.simulator
@pytest.mark.parametrize('body', sorted(BODIES))
def test_kernel_light_pdf_matches_reference(body):
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, origin, normal, u, valid, rng = _batch(BODIES[body], seed=12)
    count = len(scene.lights.kind)
    s = ls.light_sample(scene, pos, axes, origin, normal, u, valid)
    reach = np.where(s.distance < MISS, s.distance + 2 * scene.epsilon, 1.)
    position = (origin + reach[..., None] * s.direction).astype(np.float32)
    facing = -s.direction
    random = rng.normal(size=facing.shape)
    random /= np.linalg.norm(random, axis=-1, keepdims=True)
    hit_normal = np.where(rng.random(facing.shape[:2])[..., None] < .3, random, facing).astype(np.float32)
    light = ls._choice(u[..., 0], count)
    light = np.where(rng.random(light.shape) < .2, -1, light)
    want = ls.light_pdf(scene, pos, axes, origin, position, hit_normal, light, valid)
    got = kernel.light_pdf(scene, pos, axes, origin, position, hit_normal, light, valid)
    assert got.dtype == np.float32 and got.shape == valid.shape
    np.testing.assert_array_equal(got[~valid], 0)
    np.testing.assert_array_equal(got[light < 0], 0)
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6)


@pytest.mark.simulator
def test_kernel_checks_and_cache():
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, position, normal, u, valid, _ = _batch(BODY, seed=13, nray=3)
    with pytest.raises(TypeError, match='float32'):
        kernel.light_sample(scene, pos.astype(np.float64), axes, position, normal, u, valid)
    with pytest.raises(TypeError, match='float32'):
        kernel.light_pdf(scene, pos, axes, position.astype(np.float64), position, normal,
                         np.zeros(valid.shape, dtype=np.int32), valid)
    with pytest.raises(ValueError, match='G'):
        kernel.build(scene, 0)
    assert kernel.build(scene, 2) is kernel.build(scene, 2)
    assert kernel.build_pdf(scene) is kernel.build_pdf(scene)
    empty = kernel.light_sample(scene, pos, axes, position[:, :0], normal[:, :0], u[:, :0], valid[:, :0])
    assert empty.origin.shape == (2, 0, 3) and empty.pdf.shape == (2, 0)


# Suns and the environment


SUN_DIRECTION = np.array([.3, -.2, -1.]) / np.linalg.norm([.3, -.2, -1.])
SKY_PIXELS = np.random.default_rng(99).uniform(.1, 2., (8, 16, 3)).astype(np.float32)


def sunlight(angle=10., irradiance=(2., 3., 4.)):
    return PathLight.sun(direction=tuple(SUN_DIRECTION), irradiance=irradiance, angle=angle)


def sky(visible=True):
    return PathEnvironment(image=PathImage(SKY_PIXELS, srgb=False), strength=1.5, rotation=30., visible=visible)


def unit_rows(rng, count):
    v = rng.normal(size=(count, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def miss(scene, frames, direction, bsdf_pdf=None, delta=None, valid=None, **options):
    """``light_miss`` of one environment for rays given as ``(nray, 3)`` directions."""
    direction = np.asarray(direction, dtype=np.float64).reshape(1, -1, 3)
    shape = direction.shape[:2]
    bsdf_pdf = np.ones(shape) if bsdf_pdf is None else np.asarray(bsdf_pdf, dtype=np.float64).reshape(shape)
    delta = np.zeros(shape, dtype=bool) if delta is None else np.asarray(delta).reshape(shape)
    valid = np.ones(shape, dtype=bool) if valid is None else np.asarray(valid).reshape(shape)
    return ls.light_miss(scene, *frames, direction, bsdf_pdf, delta, valid, **options)


def environment_table(scene, frames, light, env=0):
    return scene.environment._replace(axes=np.asarray(frames[1][env, light], dtype=np.float64))


def test_miss_binding():
    assert MISS_LIGHT.reads == ('light_pos', 'light_axes', 'direction', 'bsdf_pdf', 'delta')
    assert MISS_LIGHT.writes == ('radiance',)


def test_sun_and_environment_in_light_list():
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(),), environment=sky()))
    np.testing.assert_array_equal(scene.lights.kind, [SUN_KIND, SPHERE, ENVIRONMENT])
    np.testing.assert_allclose(scene.lights.cos_angle[0], np.cos(np.radians(10.) / 2), rtol=1e-12)
    np.testing.assert_allclose(frames[1][0, 0][:, 2], SUN_DIRECTION, atol=1e-12)
    np.testing.assert_allclose(frames[1][0, 2], scene.environment.axes, atol=1e-12)


def test_one_minus_cos_keeps_its_digits():
    half = np.radians(np.array([.53, .01, 5., 60.])) / 2
    exact = 2 * np.sin(half / 2) ** 2
    one_minus = ls._one_minus_cos(np.cos(half))
    np.testing.assert_allclose(one_minus, exact, rtol=1e-7)
    # The kernel gets the float32 value of the float64 quotient: still accurate for a real sun.
    np.testing.assert_allclose(np.float32(one_minus[0]), exact[0], rtol=1e-6)
    table = ls._constants(setup('', PathTrace(lights=(sunlight(angle=.53),)))[0])
    np.testing.assert_allclose(table[ls._ONE_MINUS, 0], exact[0], rtol=1e-7)
    np.testing.assert_allclose(table[ls._COS_ANGLE, 0], np.cos(half[0]), rtol=1e-12)


def test_sun_samples_fill_its_cone():
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(angle=10.),)))
    count = 4000
    rng = np.random.default_rng(30)
    x = rng.uniform(-1, 1, size=(count, 3))
    s = sample(scene, frames, x, (0., 0., 1.), draws(rng, count, 0, nlight=2))
    cos_angle = np.cos(np.radians(5.))
    one_minus = 1 - cos_angle
    cos = s.direction[0] @ -SUN_DIRECTION
    assert (cos >= cos_angle - 1e-12).all()
    np.testing.assert_allclose(np.linalg.norm(s.direction[0], axis=-1), 1, rtol=1e-12)
    # Uniform over the cone: 1 - cos is uniform in [0, 1 - cos_angle].
    assert abs(np.mean((1 - cos) / one_minus) - .5) < .02
    unit = 1 / (2 * np.pi * one_minus)
    np.testing.assert_allclose(s.pdf[0], unit / 2, rtol=1e-9)
    np.testing.assert_allclose(s.radiance[0], np.tile(np.array([2., 3., 4.]) * unit, (count, 1)), rtol=1e-9)
    np.testing.assert_array_equal(s.distance[0], MISS)
    assert not s.delta.any() and s.castshadow.all()


def test_sun_pdf_integrates_to_one_over_its_cone():
    scene, frames = setup('', PathTrace(lights=(sunlight(angle=60.),)))
    count = 400_000
    radiance = miss(scene, frames, unit_rows(np.random.default_rng(31), count), mis=False)
    estimate = 4 * np.pi * np.mean(radiance[0], axis=0) / np.array([2., 3., 4.])
    np.testing.assert_allclose(estimate, 1, rtol=.02)


@pytest.mark.parametrize('tilt', [0., 60.])
def test_sun_irradiance_on_a_plane(tilt):
    scene, frames = setup('', PathTrace(lights=(sunlight(angle=.53),)))
    count = 20_000
    rng = np.random.default_rng(32)
    toward = -SUN_DIRECTION
    side = np.cross(toward, [0., 0., 1.])
    side /= np.linalg.norm(side)
    angle = np.radians(tilt)
    normal = np.cos(angle) * toward + np.sin(angle) * side
    s = sample(scene, frames, np.zeros((count, 3)), normal, draws(rng, count, 0, nlight=1))
    cos = np.maximum(s.direction[0] @ normal, 0.)
    estimate = np.mean(s.radiance[0] * (cos / s.pdf[0])[:, None], axis=0)
    np.testing.assert_allclose(estimate, np.array([2., 3., 4.]) * np.cos(angle), rtol=.01)


def test_environment_samples_follow_its_table():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky()))
    light = 1
    count = 600
    rng = np.random.default_rng(33)
    x = rng.uniform(-1, 1, size=(count, 3))
    u = draws(rng, count, light, nlight=2)
    s = sample(scene, frames, x, (0., 0., 1.), u)
    table = environment_table(scene, frames, light)
    direction, radiance, pdf = env_reference.sample(table, u[:, 1:3], np.ones(count, dtype=bool))
    np.testing.assert_allclose(s.direction[0], direction, atol=1e-12)
    np.testing.assert_allclose(s.radiance[0], radiance, rtol=1e-12)
    np.testing.assert_allclose(s.pdf[0], pdf / 2, rtol=1e-12)
    assert (s.pdf[0] > 0).all()
    np.testing.assert_array_equal(s.distance[0], MISS)
    assert not s.delta.any() and s.castshadow.all()
    # Evaluating the sampled directions repeats the pdf (except on texel edges).
    _, evaluated = env_reference.evaluate(table, s.direction[0], np.ones(count, dtype=bool))
    assert np.mean(np.isclose(evaluated / 2, s.pdf[0], rtol=1e-6)) > .95


def test_environment_frame_comes_from_the_light_axes():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky()))
    light = 1
    rotation = rotation_z(40.)
    pos = np.concatenate([frames[0], frames[0]])
    axes = np.concatenate([frames[1], frames[1]])
    axes[1, light] = rotation @ axes[0, light]
    count = 300
    rng = np.random.default_rng(34)
    x = rng.uniform(-1, 1, size=(count, 3))
    u = draws(rng, count, light, nlight=2)
    n = np.tile([0., 0., 1.], (count, 1))
    s = ls.light_sample(scene, pos, axes, np.stack([x, x]), np.stack([n, n]), np.stack([u, u]),
                        np.ones((2, count), dtype=bool))
    np.testing.assert_allclose(s.direction[1], s.direction[0] @ rotation.T, atol=1e-12)
    np.testing.assert_allclose(s.pdf[1], s.pdf[0], rtol=1e-12)
    np.testing.assert_allclose(s.radiance[1], s.radiance[0], rtol=1e-12)
    seen = ls.light_miss(scene, pos, axes, s.direction, np.ones((2, count)), np.ones((2, count), dtype=bool),
                         np.ones((2, count), dtype=bool))
    np.testing.assert_allclose(seen[1], seen[0], rtol=1e-9)


def test_light_pdf_ignores_suns_and_the_environment():
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(),), environment=sky()))
    origin = np.zeros((1, 2, 3))
    position = np.ones((1, 2, 3))
    normal = np.tile([0., 0., 1.], (1, 2, 1))
    pdf = ls.light_pdf(scene, *frames, origin, position, normal, np.array([[0, 2]]), np.ones((1, 2), dtype=bool))
    np.testing.assert_array_equal(pdf, 0)


# Light of escaping rays


def test_light_miss_without_lights_is_the_background():
    scene, frames = setup('<geom type="sphere" size=".1"/>')
    assert frames[0].shape == (1, 0, 3)
    direction = unit_rows(np.random.default_rng(40), 5)
    valid = np.array([True, True, False, True, False])
    radiance = miss(scene, frames, direction, valid=valid, background=(.1, .2, .3))
    np.testing.assert_allclose(radiance[0, valid], np.tile([.1, .2, .3], (3, 1)))
    np.testing.assert_array_equal(radiance[0, ~valid], 0)


@pytest.mark.parametrize('mis', [True, False])
def test_light_miss_ignores_delta_and_area_lights(mis):
    scene, frames = setup()
    direction = unit_rows(np.random.default_rng(41), 50)
    radiance = miss(scene, frames, direction, mis=mis, background=(.5, .25, 0.))
    np.testing.assert_allclose(radiance[0], np.tile([.5, .25, 0.], (50, 1)))


def test_light_miss_sees_the_environment():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky()))
    count = 200
    direction = unit_rows(np.random.default_rng(42), count)
    table = environment_table(scene, frames, 1)
    expected, _ = env_reference.evaluate(table, direction, np.ones(count, dtype=bool))
    for options in ({'mis': False}, {'mis': True, 'camera': True}):
        delta = np.full(count, options.get('camera', False))
        radiance = miss(scene, frames, direction, delta=delta, background=(9., 9., 9.), **options)
        np.testing.assert_allclose(radiance[0], expected, rtol=1e-12)


def test_light_miss_invisible_environment_shows_the_background_to_the_camera():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky(visible=False)))
    count = 50
    direction = unit_rows(np.random.default_rng(43), count)
    camera = miss(scene, frames, direction, delta=np.ones(count, dtype=bool), camera=True, background=(.1, .2, .3))
    np.testing.assert_allclose(camera[0], np.tile([.1, .2, .3], (count, 1)))
    table = environment_table(scene, frames, 1)
    expected, _ = env_reference.evaluate(table, direction, np.ones(count, dtype=bool))
    scattered = miss(scene, frames, direction, delta=np.ones(count, dtype=bool), background=(.1, .2, .3))
    np.testing.assert_allclose(scattered[0], expected, rtol=1e-12)


def test_light_miss_mis_weights_sum_to_one_for_the_environment():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky()))
    light = 1
    count = 500
    rng = np.random.default_rng(44)
    s = sample(scene, frames, np.zeros((count, 3)), (0., 0., 1.), draws(rng, count, light, nlight=2))
    bsdf_pdf = rng.uniform(.05, 3., count)
    weighted = miss(scene, frames, s.direction[0], bsdf_pdf=bsdf_pdf)
    plain = miss(scene, frames, s.direction[0], bsdf_pdf=bsdf_pdf, mis=False)
    w_bsdf = weighted[0, :, 0] / plain[0, :, 0]
    w_light = power_heuristic(s.pdf[0], bsdf_pdf)
    _, evaluated = env_reference.evaluate(environment_table(scene, frames, light), s.direction[0],
                                          np.ones(count, dtype=bool))
    same = np.isclose(evaluated / 2, s.pdf[0], rtol=1e-9)
    assert same.mean() > .95
    np.testing.assert_allclose((w_bsdf + w_light)[same], 1, rtol=1e-9)
    assert ((w_bsdf > 0) & (w_bsdf < 1)).all()
    # Rays from a delta lobe take weight 1.
    delta = miss(scene, frames, s.direction[0], bsdf_pdf=bsdf_pdf, delta=np.ones(count, dtype=bool))
    np.testing.assert_allclose(delta, plain, rtol=1e-12)


def test_light_miss_mis_weights_sum_to_one_for_a_sun():
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(angle=10.),)))
    count = 300
    rng = np.random.default_rng(45)
    s = sample(scene, frames, np.zeros((count, 3)), (0., 0., 1.), draws(rng, count, 0, nlight=2))
    bsdf_pdf = rng.uniform(.05, 3., count) * 100
    weighted = miss(scene, frames, s.direction[0], bsdf_pdf=bsdf_pdf)
    plain = miss(scene, frames, s.direction[0], bsdf_pdf=bsdf_pdf, mis=False)
    np.testing.assert_allclose(plain[0], s.radiance[0], rtol=1e-9)
    w_bsdf = weighted[0, :, 1] / plain[0, :, 1]
    np.testing.assert_allclose(w_bsdf + power_heuristic(s.pdf[0], bsdf_pdf), 1, rtol=1e-9)


def test_light_miss_adds_suns_inside_their_cone_only():
    scene, frames = setup('', PathTrace(lights=(sunlight(angle=10.),), environment=sky()))
    table = environment_table(scene, frames, 1)
    half = np.radians(5.)
    side = np.cross(-SUN_DIRECTION, [0., 0., 1.])
    side /= np.linalg.norm(side)
    direction = np.array([-SUN_DIRECTION,
                          np.cos(.9 * half) * -SUN_DIRECTION + np.sin(.9 * half) * side,
                          np.cos(1.1 * half) * -SUN_DIRECTION + np.sin(1.1 * half) * side,
                          SUN_DIRECTION])
    sky_radiance, _ = env_reference.evaluate(table, direction, np.ones(4, dtype=bool))
    sun = np.array([2., 3., 4.]) / (2 * np.pi * (1 - np.cos(half)))
    radiance = miss(scene, frames, direction, mis=False)[0]
    np.testing.assert_allclose(radiance[:2], sky_radiance[:2] + sun, rtol=1e-9)
    np.testing.assert_allclose(radiance[2:], sky_radiance[2:], rtol=1e-12)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_light_miss_dtype_and_float_delta(dtype):
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(),), environment=sky()))
    rng = np.random.default_rng(46)
    pos, axes = (frame.astype(dtype) for frame in frames)
    direction = unit_rows(rng, 6).astype(dtype)[None]
    bsdf_pdf = rng.uniform(.1, 1., (1, 6)).astype(dtype)
    flags = np.array([[True, False, True, False, False, True]])
    valid = np.ones((1, 6), dtype=bool)
    radiance = ls.light_miss(scene, pos, axes, direction, bsdf_pdf, flags, valid)
    assert radiance.dtype == dtype and radiance.shape == (1, 6, 3)
    floats = ls.light_miss(scene, pos, axes, direction, bsdf_pdf, flags.astype(dtype), valid)
    np.testing.assert_array_equal(floats, radiance)


def test_light_miss_checks():
    scene, frames = setup(BALL_XML, PathTrace(environment=sky()))
    direction = np.tile([0., 0., 1.], (1, 2, 1))
    pdf = np.ones((1, 2))
    flags = np.zeros((1, 2), dtype=bool)
    valid = np.ones((1, 2), dtype=bool)
    with pytest.raises(ValueError, match='background'):
        ls.light_miss(scene, *frames, direction, pdf, flags, valid, background=(1., 2.))
    with pytest.raises(ValueError, match='background'):
        ls.light_miss(scene, *frames, direction, pdf, flags, valid, background=(1., np.nan, 0.))
    with pytest.raises(TypeError, match='delta'):
        ls.light_miss(scene, *frames, direction, pdf, flags.astype(int), valid)
    with pytest.raises(ValueError, match='delta'):
        ls.light_miss(scene, *frames, direction, pdf, flags[:, :1], valid)
    with pytest.raises(ValueError, match='bsdf_pdf'):
        ls.light_miss(scene, *frames, direction, pdf[:, :1], flags, valid)
    with pytest.raises(TypeError, match='bsdf_pdf'):
        ls.light_miss(scene, *frames, direction, pdf.astype(int), flags, valid)
    with pytest.raises(ValueError, match='direction'):
        ls.light_miss(scene, *frames, direction[..., :2], pdf, flags, valid)
    with pytest.raises(ValueError, match='light_pos'):
        ls.light_miss(scene, frames[0][:, :1], frames[1], direction, pdf, flags, valid)


# Kernels with suns and the environment against the reference (NKI simulator)


LIGHT_SCENES = {
    'sun': (BALL_XML, lambda: PathTrace(lights=(sunlight(),))),
    'environment': (PANEL_XML, lambda: PathTrace(environment=sky())),
    'everything': (BODY, lambda: PathTrace(lights=(sunlight(),), environment=sky())),
}


def _light_batch(name, seed, nray=150):
    """A float32 batch over two environments of a scene with suns or an environment (see ``_batch``)."""
    body, settings = LIGHT_SCENES[name]
    scene, frames = setup(body, settings())
    rotation, offset = rotation_z(40), np.array([.3, -.2, .1])
    pos, axes = (frame.astype(np.float32) for frame in two_envs(frames, rotation, offset))
    rng = np.random.default_rng(seed)
    x = rng.uniform([-2.5, -1, -1], [2.5, 1, 1.2], size=(nray, 3))
    position = np.stack([x, x @ rotation.T + offset]).astype(np.float32)
    normal = np.stack([unit_rows(rng, nray), unit_rows(rng, nray)]).astype(np.float32)
    u = rng.random((2, nray, 4)).astype(np.float32)
    valid = rng.random((2, nray)) < .9
    return scene, pos, axes, position, normal, u, valid, rng


def _lanes_close(got, want, rtol, atol):
    """Per-lane closeness of ``(nenv, nray[, k])`` arrays."""
    close = np.isclose(got, want, rtol=rtol, atol=atol)
    return close.reshape(*close.shape[:2], -1).all(axis=-1)


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(LIGHT_SCENES))
def test_kernel_light_sample_with_suns_and_environment(name):
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, position, normal, u, valid, _ = _light_batch(name, seed=50)
    want = ls.light_sample(scene, pos, axes, position, normal, u, valid)
    got = kernel.light_sample(scene, pos, axes, position, normal, u, valid)
    np.testing.assert_array_equal(got.delta, want.delta)
    np.testing.assert_array_equal(got.castshadow, want.castshadow)
    np.testing.assert_array_equal(got.distance == MISS, want.distance == MISS)
    close = (_lanes_close(got.direction, want.direction, 1e-3, 2e-4)
             & _lanes_close(got.origin, want.origin, 1e-3, 1e-4)
             & _lanes_close(got.radiance, want.radiance, 1e-3, 1e-5)
             & _lanes_close(got.pdf, want.pdf, 2e-3, 1e-6))
    chosen = np.asarray(scene.lights.kind)[ls._choice(u[..., 0], len(scene.lights.kind))]
    environment = chosen == ENVIRONMENT
    assert close[~environment].all()
    if environment.any():
        # A uniform on a step of the importance tables may pick the next texel in float32.
        assert close[environment].mean() > .98
    finite = want.distance < MISS
    np.testing.assert_allclose(got.distance[finite], want.distance[finite], rtol=1e-3, atol=1e-4)


def _miss_directions(scene, axes, rng, nray):
    """Random directions; a third of them near the first sun's axis (inside and outside its cone)."""
    direction = np.stack([unit_rows(rng, nray), unit_rows(rng, nray)])
    suns = np.flatnonzero(np.asarray(scene.lights.kind) == SUN_KIND)
    if suns.size:
        near = -axes[:, suns[0], :, 2][:, None, :] + .1 * rng.normal(size=(2, nray // 3, 3))
        direction[:, :nray // 3] = near / np.linalg.norm(near, axis=-1, keepdims=True)
    return direction.astype(np.float32)


MISS_CASES = [
    ('sun', {}), ('sun', {'mis': False}), ('environment', {}), ('environment', {'camera': True}),
    ('everything', {'background': (.1, .2, .3)}), ('everything', {'mis': False, 'camera': True}),
]


@pytest.mark.simulator
@pytest.mark.parametrize('name,options', MISS_CASES)
def test_kernel_light_miss_matches_reference(name, options):
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, _, _, _, valid, rng = _light_batch(name, seed=51)
    nray = valid.shape[1]
    direction = _miss_directions(scene, axes, rng, nray)
    bsdf_pdf = rng.uniform(.05, 3., valid.shape).astype(np.float32)
    delta = rng.random(valid.shape) < .3
    want = ls.light_miss(scene, pos, axes, direction, bsdf_pdf, delta, valid, **options)
    got = kernel.light_miss(scene, pos, axes, direction, bsdf_pdf, delta, valid, **options)
    assert got.dtype == np.float32 and got.shape == (*valid.shape, 3)
    np.testing.assert_array_equal(got[~valid], 0)
    close = _lanes_close(got, want, 2e-3, 1e-5)
    if scene.environment is None:
        assert close.all()
    else:
        # A direction on a texel edge may read the neighbouring texel in float32.
        assert close[valid].mean() > .98


@pytest.mark.simulator
@pytest.mark.parametrize('body', ['', LAMP_XML])
def test_kernel_light_miss_without_environment(body):
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, frames = setup(body or '<geom type="sphere" size=".1"/>')
    pos, axes = (frame.astype(np.float32) for frame in frames)
    count = 20
    direction = unit_rows(np.random.default_rng(52), count).astype(np.float32)[None]
    valid = np.arange(count)[None] % 4 != 0
    got = kernel.light_miss(scene, pos, axes, direction, np.ones((1, count), np.float32),
                            np.zeros((1, count), dtype=bool), valid, background=(.5, .25, .125))
    np.testing.assert_allclose(got[valid], np.tile([.5, .25, .125], (int(valid.sum()), 1)), rtol=1e-6)
    np.testing.assert_array_equal(got[~valid], 0)


@pytest.mark.simulator
def test_kernel_zero_lanes_are_finite():
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, *_ = _light_batch('everything', seed=53, nray=4)
    zeros3 = np.zeros((2, 4, 3), np.float32)
    valid = np.ones((2, 4), dtype=bool)
    s = kernel.light_sample(scene, np.zeros_like(pos), np.zeros_like(axes), zeros3, zeros3,
                            np.zeros((2, 4, 4), np.float32), valid)
    for name in ('origin', 'direction', 'radiance', 'pdf'):
        assert np.isfinite(getattr(s, name)).all(), name
    radiance = kernel.light_miss(scene, np.zeros_like(pos), np.zeros_like(axes), zeros3,
                                 np.zeros((2, 4), np.float32), np.zeros((2, 4), np.float32), valid)
    assert np.isfinite(radiance).all()


@pytest.mark.simulator
def test_kernel_light_miss_checks_and_cache():
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    scene, pos, axes, *_ = _light_batch('everything', seed=54, nray=3)
    direction = np.tile(np.float32([0, 0, 1]), (2, 3, 1))
    pdf = np.ones((2, 3), np.float32)
    flags = np.zeros((2, 3), dtype=bool)
    valid = np.ones((2, 3), dtype=bool)
    with pytest.raises(TypeError, match='float32'):
        kernel.light_miss(scene, pos, axes, direction.astype(np.float64), pdf, flags, valid)
    with pytest.raises(ValueError, match='G'):
        kernel.build_miss(scene, 0)
    assert kernel.build_miss(scene, 2) is kernel.build_miss(scene, 2)
    assert kernel.build_miss(scene, 1, background=(1., 0., 0.)) is not kernel.build_miss(scene, 1)
    assert kernel.build_miss(scene, 1, camera=True) is not kernel.build_miss(scene, 1)
    empty = kernel.light_miss(scene, pos, axes, direction[:, :0], pdf[:, :0], flags[:, :0], valid[:, :0])
    assert empty.shape == (2, 0, 3)


# Escaping rays with a zero or NaN direction (a diverged environment) are read as +z on every device

UP_LANES = np.array([[0., 0., 1.], [np.nan, np.nan, np.nan], [0., 0., 0.], [np.nan, 0., 1.], [.6, 0., .8],
                     [0., .6, -.8]])
UP_BAD = np.array([False, True, True, True, False, False])


def test_light_miss_reads_zero_and_nan_directions_as_up():
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(angle=60.),), environment=sky()))
    for options in ({}, {'mis': False}):
        radiance = miss(scene, frames, UP_LANES, **options)[0]
        assert np.isfinite(radiance).all()
        for lane in (1, 2, 3):
            np.testing.assert_array_equal(radiance[lane], radiance[0])
        alone = miss(scene, frames, UP_LANES[4:], **options)[0]
        np.testing.assert_array_equal(radiance[4:], alone)
    sky_scene, sky_frames = setup(BALL_XML, PathTrace(environment=sky()))
    zenith, _ = env_reference.evaluate(environment_table(sky_scene, sky_frames, 1), np.array([[0., 0., 1.]]),
                                       np.ones(1, dtype=bool))
    seen = miss(sky_scene, sky_frames, UP_LANES[:4], mis=False)[0]
    np.testing.assert_allclose(seen, np.tile(zenith, (4, 1)), rtol=1e-12)


@pytest.mark.simulator
def test_kernel_light_miss_reads_zero_and_nan_directions_as_up():
    from neuron_sim.render.pathtrace.pathtrace_light_sample import kernel

    pixels = SKY_PIXELS.copy()
    pixels[0] = pixels[0, 0]  # the zenith row reads the same at every column (no texel-edge flips in float32)
    environment = PathEnvironment(image=PathImage(pixels, srgb=False), strength=1.5, rotation=30.)
    scene, frames = setup(BALL_XML, PathTrace(lights=(sunlight(angle=60.),), environment=environment))
    pos, axes = (frame.astype(np.float32) for frame in two_envs(frames, rotation_z(40), np.array([.3, -.2, .1])))
    direction = np.stack([UP_LANES, UP_LANES[::-1]]).astype(np.float32)
    bad = np.stack([UP_BAD, UP_BAD[::-1]])
    replaced = np.where(bad[..., None], np.float32([0, 0, 1]), direction)
    shape = bad.shape
    bsdf_pdf = np.full(shape, .5, np.float32)
    delta = np.arange(shape[1])[None] % 2 == np.arange(2)[:, None]
    valid = np.ones(shape, dtype=bool)
    for options in ({}, {'mis': False}):
        want = ls.light_miss(scene, pos, axes, direction, bsdf_pdf, delta, valid, **options)
        got = kernel.light_miss(scene, pos, axes, direction, bsdf_pdf, delta, valid, **options)
        assert np.isfinite(got).all() and np.isfinite(want).all()
        np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-5)
        np.testing.assert_array_equal(want, ls.light_miss(scene, pos, axes, replaced, bsdf_pdf, delta, valid,
                                                          **options))
        np.testing.assert_array_equal(got, kernel.light_miss(scene, pos, axes, replaced, bsdf_pdf, delta, valid,
                                                             **options))
