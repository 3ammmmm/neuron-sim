"""Path tracing settings and scene tables: validation of the settings, images, materials, lights, environment and
denoising; materials and overrides (nine columns, alpha, cutouts, normal scale, emission strength), lights and
emitters, model light overrides, world lights and the environment light, mesh tiles and face tangents, visibility,
refused geometry, light frames, the cache key, texture slots from model roles and overrides, texture images and the
demo room.
"""

import dataclasses
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.render.core.camera_lens.static import Lens
from neuron_sim.render.pathtrace.pathtrace_environment import host as environment_host
from neuron_sim.render.pathtrace.pathtrace_film import reference as film
from neuron_sim.render.pathtrace.pathtrace_scene import host
from neuron_sim.render.pathtrace.pathtrace_scene.static import (
    BOX, DIRECTIONAL, ENV_TEXELS, ENVIRONMENT, MATERIAL, MAX_LIGHTS, MISS, OUTPUTS, POINT, RECT, SPHERE, SPOT, SUN,
    TEXTURE_SLOTS, TILE, TONEMAPS, VISUAL_GROUPS, Denoise, PathEnvironment, PathImage, PathLight, PathMaterial,
    PathTrace,
)
from neuron_sim.runtime import loader
from neuron_sim.types import GeomType

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / 'examples' / 'assets' / 'pathtrace_room.xml'
CAMERA = '<camera name="eye" pos="0 -4 1" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'


def build(body, assets='', camera=True):
    """A tiny model: optional assets, one camera (first, so geom ids follow ``body``), then ``body``."""
    asset = f'<asset>{assets}</asset>' if assets else ''
    source = f'<mujoco>{asset}<worldbody>{CAMERA if camera else ""}{body}</worldbody></mujoco>'
    mjm = mujoco.MjModel.from_xml_string(source)
    return mjm, loader.put_model(mjm)


def mesh_id(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, name)


def uv_sphere(lat, lon):
    """Vertex and face strings of a closed unit sphere with outward winding: 2 lon + 2 lon (lat - 2) faces."""
    vertices = [(0., 0., 1.), (0., 0., -1.)]
    for i in range(1, lat):
        theta = math.pi * i / lat
        for j in range(lon):
            phi = 2 * math.pi * j / lon
            vertices.append((math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)))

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
    return vertex, face, len(faces)


def srgb_to_linear(values):
    """The sRGB decoding written out on its own: ``x / 12.92`` up to 0.04045, else ``((x + .055) / 1.055)^2.4``."""
    x = np.asarray(values, np.float64)
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


# Settings and materials


def test_pathtrace_defaults_and_hash():
    settings = PathTrace()
    assert (settings.spp, settings.bounces, settings.rr_depth, settings.seed) == (16, 4, 3, 0)
    assert settings.background == (0., 0., 0.) and settings.materials == () and settings.lenses == ()
    assert settings.geomgroup == VISUAL_GROUPS == (True, True, True, False, False, False)
    assert PathTrace(geomgroup=None).geomgroup is None
    assert settings.jitter and settings.light_sampling and settings.textures
    assert hash(settings) == hash(PathTrace()) and settings == PathTrace()
    assert len({PathTrace(), PathTrace(spp=1), PathTrace(spp=1)}) == 2


def test_pathtrace_normalises_mappings_and_arrays():
    glass = PathMaterial.glass(1.4)
    from_mapping = PathTrace(materials={'glass': glass, 3: PathMaterial(roughness=.5), ('geom', 'ball'): glass},
                             lenses={2: Lens('fisheye', .75), 0: Lens()}, background=np.array([1, 2, 3]),
                             geomgroup=[1, 0, 1, 1, 0, 1], seed=np.uint32(7))
    from_pairs = PathTrace(materials=[('glass', glass), (3, PathMaterial(roughness=.5)), (['geom', 'ball'], glass)],
                           lenses=[(0, Lens()), (2, Lens('fisheye', .75))], background=(1., 2., 3.),
                           geomgroup=(True, False, True, True, False, True), seed=7)
    assert from_mapping == from_pairs and hash(from_mapping) == hash(from_pairs)
    assert from_mapping.materials[2][0] == ('geom', 'ball')
    assert [camera for camera, _ in from_mapping.lenses] == [0, 2]
    assert from_mapping.background == (1., 2., 3.) and all(type(v) is float for v in from_mapping.background)
    assert from_mapping.geomgroup == (True, False, True, True, False, True)
    assert type(from_mapping.seed) is int
    assert PathTrace(geomgroup=()).geomgroup is None
    replaced = dataclasses.replace(from_mapping, spp=2)
    assert replaced.spp == 2 and replaced.materials == from_mapping.materials


@pytest.mark.parametrize('field,value,error', [
    ('spp', 0, ValueError), ('spp', 1.5, TypeError), ('spp', True, TypeError), ('bounces', -1, ValueError),
    ('rr_depth', -1, ValueError), ('seed', -1, ValueError), ('seed', 2**32, ValueError),
    ('background', (1, 1), ValueError), ('background', (1, -1, 0), ValueError),
    ('background', (np.nan, 0, 0), ValueError), ('background', 'red', TypeError),
    ('exposure', -1, ValueError), ('exposure', np.inf, ValueError), ('clamp', -.5, ValueError),
    ('jitter', 1, TypeError), ('light_sampling', 'yes', TypeError), ('textures', None, TypeError),
    ('materials', {'a': 1}, TypeError), ('materials', {-1: PathMaterial()}, ValueError),
    ('materials', {True: PathMaterial()}, TypeError), ('materials', {('geom',): PathMaterial()}, ValueError),
    ('materials', {('mesh', 0): PathMaterial()}, ValueError), ('materials', {'': PathMaterial()}, ValueError),
    ('materials', [('a', PathMaterial()), ('a', PathMaterial())], ValueError), ('materials', 5, TypeError),
    ('emission_scale', -1, ValueError), ('light_scale', np.nan, ValueError),
    ('geomgroup', (1, 1), ValueError), ('geomgroup', 'abc', TypeError),
    ('lenses', {0: 'fisheye'}, TypeError), ('lenses', {-1: Lens()}, ValueError),
    ('lenses', [(0, Lens()), (0, Lens())], ValueError), ('epsilon', 0, ValueError), ('epsilon', -1e-3, ValueError),
])
def test_pathtrace_rejects(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        PathTrace(**{field: value})


@pytest.mark.parametrize('field,value,error', [
    ('base_color', (1, 1), ValueError), ('base_color', (1, 1, -1), ValueError),
    ('emission', (np.inf, 0, 0), ValueError),
    ('metallic', 1.5, ValueError), ('roughness', -.1, ValueError), ('specular', 2, ValueError),
    ('transmission', -1, ValueError), ('ior', 0, ValueError), ('ior', -1.5, ValueError), ('metallic', True, TypeError),
    ('roughness', 'rough', TypeError),
])
def test_path_material_rejects(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        PathMaterial(**{field: value})


def test_path_material_constructors():
    assert PathMaterial() == PathMaterial() and all(value is None for value in dataclasses.astuple(PathMaterial()))
    diffuse = PathMaterial.diffuse([.5, .5, .5])
    assert diffuse.base_color == (.5, .5, .5)
    assert (diffuse.metallic, diffuse.specular, diffuse.transmission) == (0, 0, 0)
    metal = PathMaterial.metal((.9, .8, .6), .25)
    assert (metal.metallic, metal.roughness, metal.transmission) == (1., .25, 0.)
    glass = PathMaterial.glass(1.3)
    assert (glass.transmission, glass.ior, glass.base_color) == (1., 1.3, (1., 1., 1.))
    emitter = PathMaterial.emitter((12, 12, 10))
    assert emitter.base_color == (0., 0., 0.) and emitter.emission == (12., 12., 10.) and emitter.specular == 0
    assert len({diffuse, PathMaterial.diffuse((.5, .5, .5)), metal, glass, emitter}) == 4


def test_constants():
    assert MISS == float(np.finfo(np.float32).max) and TILE == 102 and MAX_LIGHTS == 64
    assert len(MATERIAL) == 9 and MATERIAL[:3] == ('red', 'green', 'blue') and MATERIAL[7] == 'ior'
    assert MATERIAL[-1] == 'transmission_roughness'
    assert (SPOT, DIRECTIONAL, POINT, SPHERE, RECT, BOX, SUN, ENVIRONMENT) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert TEXTURE_SLOTS == ('base_color', 'emission', 'roughness', 'metallic', 'normal', 'alpha')
    assert OUTPUTS == ('linear', 'srgb', 'albedo', 'normal', 'depth', 'segmentation', 'denoised', 'denoised_srgb')
    assert TONEMAPS == ('none', 'filmic') and ENV_TEXELS == 2048


# Images, materials, lights, environment, denoising and outputs


def pixels(shape=(2, 3, 3), dtype=np.uint8, seed=0):
    """A small deterministic image: uint8 codes or float values in [0, 4)."""
    rng = np.random.default_rng(seed)
    if np.dtype(dtype) == np.uint8:
        return rng.integers(0, 256, size=shape).astype(np.uint8)
    return (4 * rng.random(size=shape)).astype(dtype)


def test_path_image_storage():
    source = pixels((4, 5, 3))
    image = PathImage(source)
    assert image.srgb and (image.height, image.width, image.channels) == (4, 5, 3)
    assert image.pixels.dtype == np.uint8 and image.pixels.flags.c_contiguous and not image.pixels.flags.writeable
    np.testing.assert_array_equal(image.pixels, source)
    source[0, 0, 0] ^= 1
    assert image.pixels[0, 0, 0] != source[0, 0, 0]
    floats = PathImage(pixels((3, 2, 4), np.float64), srgb=False)
    assert floats.pixels.dtype == np.float32 and floats.channels == 4 and not floats.srgb
    gray = PathImage(pixels((3, 2)))
    assert gray.pixels.shape == (3, 2, 1) and gray.channels == 1
    assert PathImage(pixels((1, 1, 1), np.float32)).pixels.shape == (1, 1, 1)
    half = PathImage(pixels((2, 2, 3), np.float16))
    assert half.pixels.dtype == np.float32
    assert PathImage([[0., 1.], [2., 3.]]).pixels.shape == (2, 2, 1)


def test_path_image_digest_equality_and_hash():
    first, second = PathImage(pixels()), PathImage(pixels())
    assert first.pixels is not second.pixels
    assert first == second and hash(first) == hash(second) and first.digest == second.digest
    assert len(first.digest) == 64 and int(first.digest, 16) >= 0
    assert len({first, second}) == 1 and {first: 1}[second] == 1
    assert first != PathImage(pixels(), srgb=False) and first.digest == PathImage(pixels(), srgb=False).digest
    changed = pixels()
    changed[1, 2, 0] ^= 1
    assert first != PathImage(changed) and first.digest != PathImage(changed).digest
    codes = pixels()
    assert PathImage(codes) != PathImage(codes.astype(np.float32))
    assert PathImage(codes.reshape(3, 2, 3)) != PathImage(codes)
    assert PathImage(codes[:, :, 0]) == PathImage(codes[:, :, :1])
    assert PathImage(np.asfortranarray(codes)) == PathImage(codes)
    assert PathImage(codes.astype(np.float64)) == PathImage(codes.astype(np.float32))
    assert first != 'image' and first != codes.tobytes()
    flipped = dataclasses.replace(first, srgb=False)
    assert flipped.digest == first.digest and flipped != first and not flipped.srgb
    assert 'digest' in repr(first) and 'pixels' not in repr(first)


@pytest.mark.parametrize('value,error', [
    ('pixels', TypeError), (b'\x00\x01', TypeError), (np.zeros((2, 2, 3), np.int64), TypeError),
    (np.zeros((2, 2, 3), bool), TypeError), (np.array([[None]]), TypeError), (np.zeros((2, 2, 2)), ValueError),
    (np.zeros((2, 2, 5)), ValueError), (np.zeros(3), ValueError), (np.zeros((2, 2, 3, 1)), ValueError),
    (np.zeros((0, 3, 3)), ValueError), (np.zeros((2, 0)), ValueError), (np.full((2, 2), np.nan), ValueError),
    (np.full((2, 2, 3), np.inf), ValueError), (np.full((2, 2, 3), -.5), ValueError),
    (np.full((2, 2, 3), 1e300), ValueError),
])
def test_path_image_rejects(value, error):
    with pytest.raises(error, match='pathtrace'):
        PathImage(value)


@pytest.mark.parametrize('srgb', [1, 'yes', None])
def test_path_image_rejects_srgb(srgb):
    with pytest.raises(TypeError, match='pathtrace'):
        PathImage(pixels(), srgb=srgb)


def test_path_material_new_fields():
    material = PathMaterial()
    for name in ('emission_strength', 'transmission_roughness', 'alpha', 'alpha_cutoff', 'normal_scale'):
        assert getattr(material, name) is None
    for slot in TEXTURE_SLOTS:
        assert getattr(material, f'{slot}_texture') is None
    image = PathImage(pixels())
    chosen = PathMaterial(emission_strength=np.float32(3), transmission_roughness=1, alpha=0, alpha_cutoff=.5,
                          normal_scale=-2, base_color_texture=np.int64(3), emission_texture='glow',
                          roughness_texture=image, metallic_texture=image, normal_texture=False,
                          alpha_texture=np.False_)
    assert chosen.emission_strength == 3. and type(chosen.emission_strength) is float
    assert (chosen.transmission_roughness, chosen.alpha, chosen.alpha_cutoff, chosen.normal_scale) == (1., 0., .5, -2.)
    assert chosen.base_color_texture == 3 and type(chosen.base_color_texture) is int
    assert chosen.emission_texture == 'glow' and chosen.roughness_texture is image and chosen.metallic_texture is image
    assert chosen.normal_texture is False and chosen.alpha_texture is False
    same = dataclasses.replace(chosen, roughness_texture=PathImage(pixels()), metallic_texture=PathImage(pixels()))
    assert same == chosen and hash(same) == hash(chosen)
    assert dataclasses.replace(chosen, normal_texture=None) != chosen


@pytest.mark.parametrize('field,value,error', [
    ('emission_strength', -1, ValueError), ('emission_strength', np.inf, ValueError),
    ('emission_strength', True, TypeError), ('transmission_roughness', 1.5, ValueError),
    ('transmission_roughness', -.1, ValueError), ('alpha', 2, ValueError), ('alpha', -1, ValueError),
    ('alpha', True, TypeError), ('alpha_cutoff', 1.1, ValueError), ('alpha_cutoff', 'half', TypeError),
    ('normal_scale', np.nan, ValueError), ('normal_scale', 'flat', TypeError),
    *[(f'{slot}_texture', value, error) for slot in TEXTURE_SLOTS for value, error in [
        (True, TypeError), (np.True_, TypeError), (-1, ValueError), ('', ValueError), (1.5, TypeError),
        (np.zeros((2, 2, 3)), TypeError), ({'texture': 1}, TypeError)]],
])
def test_path_material_rejects_new_fields(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        PathMaterial(**{field: value})


def test_path_material_glass_and_cutout():
    assert PathMaterial.glass().transmission_roughness == 0.
    rough = PathMaterial.glass(1.4, (.9, 1, .9), roughness=.3)
    assert (rough.transmission, rough.ior, rough.transmission_roughness) == (1., 1.4, .3)
    assert rough.base_color == (.9, 1., .9)
    image = PathImage(pixels((4, 4)), srgb=False)
    cut = PathMaterial.cutout(image, .25)
    assert cut.alpha_texture == image and cut.alpha_cutoff == .25
    others = [field.name for field in dataclasses.fields(PathMaterial) if field.name not in ('alpha_texture',
                                                                                              'alpha_cutoff')]
    assert all(getattr(cut, name) is None for name in others)
    named = PathMaterial.cutout('mask')
    assert named.alpha_texture == 'mask' and named.alpha_cutoff == .5
    with pytest.raises(ValueError, match='pathtrace'):
        PathMaterial.cutout(image, 1.5)
    with pytest.raises(ValueError, match='pathtrace'):
        PathMaterial.glass(roughness=2)


def test_path_light_new_lights_defaults():
    point = PathLight(kind='point', position=np.array([0, 0, 1]))
    assert point.source is None and point.position == (0., 0., 1.) and point.direction is None
    assert (point.color, point.intensity, point.castshadow) == ((1., 1., 1.), 1., True)
    assert (point.angle, point.cutoff, point.exponent) == (None, None, None)
    assert PathLight(kind='point', position=(0, 0, 1), angle=0).angle == 0
    spot = PathLight(kind='spot', position=(0, 0, 2), direction=(0, 0, -3), castshadow=False)
    assert spot.direction == (0., 0., -1.) and (spot.cutoff, spot.exponent, spot.castshadow) == (45., 0., False)
    assert spot.angle is None
    directional = PathLight(kind='directional', direction=(1, 1, 0))
    np.testing.assert_allclose(directional.direction, [2**-.5, 2**-.5, 0])
    assert directional.angle == 0. and directional.position is None and directional.cutoff is None


def test_path_light_constructors():
    sun = PathLight.sun()
    assert (sun.kind, sun.direction, sun.color, sun.intensity, sun.angle) == ('directional', (0., 0., -1.),
                                                                             (1., 1., 1.), 1., .53)
    colored = PathLight.sun((0, 1, -1), irradiance=(2, 3, 4), angle=0)
    assert colored.color == (2., 3., 4.) and colored.intensity == 1. and colored.angle == 0.
    np.testing.assert_allclose(colored.direction, [0, 2**-.5, -2**-.5])
    white = PathLight.sun(irradiance=5)
    assert white.color == (1., 1., 1.) and white.intensity == 5.
    point = PathLight.point((1, 2, 3), intensity=(4, 5, 6))
    assert (point.kind, point.position, point.color, point.intensity) == ('point', (1., 2., 3.), (4., 5., 6.), 1.)
    assert PathLight.point((0, 0, 0), intensity=2.).intensity == 2.
    spot = PathLight.spot((0, 0, 3), (0, 0, -1), intensity=(1, 0, 0), cutoff=30, exponent=2)
    assert (spot.kind, spot.color, spot.cutoff, spot.exponent) == ('spot', (1., 0., 0.), 30., 2.)
    assert sun == PathLight.sun() and hash(sun) == hash(PathLight.sun()) and len({sun, PathLight.sun(), point}) == 2
    with pytest.raises(ValueError, match='pathtrace'):
        PathLight.sun(angle=180)
    with pytest.raises(ValueError, match='pathtrace'):
        PathLight.point((0, 0, 0), intensity=-1.)


def test_path_light_overrides():
    named = PathLight(source='lamp', intensity=2)
    assert named.source == 'lamp' and named.intensity == 2. and named.kind is None
    assert (named.color, named.castshadow, named.angle, named.cutoff, named.exponent) == (None,) * 5
    by_id = PathLight(source=np.int64(1), castshadow=False, color=(1, 0, 0))
    assert by_id.source == 1 and type(by_id.source) is int and by_id.color == (1., 0., 0.)
    assert PathLight(source=2, kind='directional', angle=1).angle == 1.
    assert PathLight(source=2, angle=1).angle == 1.
    assert PathLight(source=0, kind='spot', cutoff=20, exponent=1).cutoff == 20.


@pytest.mark.parametrize('fields,error', [
    ({}, ValueError), ({'kind': 'area', 'position': (0, 0, 0)}, ValueError), ({'kind': 1}, TypeError),
    ({'source': True}, TypeError), ({'source': -1}, ValueError), ({'source': ''}, ValueError),
    ({'source': 1.5}, TypeError), ({'kind': 'point'}, ValueError),
    ({'kind': 'spot', 'position': (0, 0, 1)}, ValueError),
    ({'kind': 'directional'}, ValueError), ({'kind': 'directional', 'direction': (0, 0, 0)}, ValueError),
    ({'kind': 'directional', 'direction': (0, 1)}, ValueError),
    ({'kind': 'directional', 'direction': (np.nan, 0, 1)}, ValueError),
    ({'kind': 'directional', 'direction': 'down'}, TypeError),
    ({'kind': 'point', 'position': (np.inf, 0, 0)}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'color': (-1, 0, 0)}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'intensity': -1}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'intensity': True}, TypeError),
    ({'kind': 'directional', 'direction': (0, 0, -1), 'angle': 180}, ValueError),
    ({'kind': 'directional', 'direction': (0, 0, -1), 'angle': -1}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'angle': 1}, ValueError),
    ({'kind': 'spot', 'position': (0, 0, 1), 'direction': (0, 0, -1), 'angle': .5}, ValueError),
    ({'kind': 'spot', 'position': (0, 0, 1), 'direction': (0, 0, -1), 'cutoff': 0}, ValueError),
    ({'kind': 'spot', 'position': (0, 0, 1), 'direction': (0, 0, -1), 'cutoff': 181}, ValueError),
    ({'kind': 'spot', 'position': (0, 0, 1), 'direction': (0, 0, -1), 'exponent': -1}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'cutoff': 30}, ValueError),
    ({'kind': 'directional', 'direction': (0, 0, -1), 'exponent': 1}, ValueError),
    ({'kind': 'directional', 'direction': (0, 0, -1), 'position': (0, 0, 1)}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'direction': (0, 0, -1)}, ValueError),
    ({'kind': 'point', 'position': (0, 0, 1), 'castshadow': 1}, TypeError),
    ({'source': 0, 'position': (0, 0, 1)}, ValueError), ({'source': 'lamp', 'direction': (0, 0, -1)}, ValueError),
    ({'source': 0, 'kind': 'point', 'angle': 2}, ValueError), ({'source': 0, 'kind': 'spot', 'angle': 2}, ValueError),
    ({'source': 0, 'kind': 'point', 'cutoff': 10}, ValueError),
])
def test_path_light_rejects(fields, error):
    with pytest.raises(error, match='pathtrace'):
        PathLight(**fields)


def test_path_environment():
    environment = PathEnvironment()
    assert (environment.color, environment.image, environment.strength, environment.rotation) == ((1., 1., 1.), None,
                                                                                                  1., 0.)
    assert environment.texels == ENV_TEXELS and environment.visible
    image = PathImage(pixels((8, 16, 3), np.float32), srgb=False)
    chosen = PathEnvironment(color=np.array([1, 2, 3]), image=image, strength=np.float64(.5), rotation=-450,
                             texels=np.int64(64), visible=False)
    assert chosen.color == (1., 2., 3.) and chosen.image is image and chosen.strength == .5
    assert chosen.rotation == -450. and chosen.texels == 64 and type(chosen.texels) is int and not chosen.visible
    same = PathEnvironment(color=(1, 2, 3), image=PathImage(pixels((8, 16, 3), np.float32), srgb=False),
                           strength=.5, rotation=-450, texels=64, visible=False)
    assert same == chosen and hash(same) == hash(chosen)
    assert dataclasses.replace(chosen, image=PathImage(pixels((8, 16, 3), np.float32, seed=1))) != chosen


@pytest.mark.parametrize('field,value,error', [
    ('color', (1, 1), ValueError), ('color', (-1, 0, 0), ValueError), ('color', 'sky', TypeError),
    ('image', np.zeros((2, 2, 3)), TypeError), ('image', 'sky.hdr', TypeError), ('strength', -1, ValueError),
    ('strength', np.nan, ValueError), ('rotation', np.inf, ValueError), ('rotation', True, TypeError),
    ('texels', 0, ValueError), ('texels', 2.5, TypeError), ('texels', True, TypeError), ('visible', 1, TypeError),
])
def test_path_environment_rejects(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        PathEnvironment(**{field: value})


def test_denoise():
    denoise = Denoise()
    assert (denoise.iterations, denoise.sigma_color, denoise.sigma_normal, denoise.sigma_depth,
            denoise.sigma_albedo) == (5, .6, .2, .05, .1)
    assert denoise.demodulate and not denoise.temporal
    assert (denoise.max_frames, denoise.depth_tolerance) == (16, .02)
    assert Denoise(iterations=1).iterations == 1 and Denoise(iterations=np.int32(8)).iterations == 8
    chosen = Denoise(temporal=True, max_frames=4, demodulate=False, sigma_depth=1)
    assert chosen.temporal and chosen.max_frames == 4 and not chosen.demodulate and chosen.sigma_depth == 1.
    assert chosen == Denoise(temporal=True, max_frames=4, demodulate=False, sigma_depth=1.)
    assert len({chosen, denoise}) == 2


@pytest.mark.parametrize('field,value,error', [
    ('iterations', 0, ValueError), ('iterations', 9, ValueError), ('iterations', 2., TypeError),
    ('iterations', True, TypeError), ('sigma_color', 0, ValueError), ('sigma_normal', -1, ValueError),
    ('sigma_depth', np.inf, ValueError), ('sigma_albedo', 0., ValueError), ('sigma_color', 'wide', TypeError),
    ('depth_tolerance', 0, ValueError), ('max_frames', 0, ValueError), ('max_frames', 1.5, TypeError),
    ('demodulate', 1, TypeError), ('temporal', None, TypeError),
])
def test_denoise_rejects(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        Denoise(**{field: value})


def test_pathtrace_new_defaults():
    settings = PathTrace()
    assert settings.environment is None and settings.lights == () and settings.cutout_layers == 4
    assert settings.outputs == ('linear', 'srgb') and settings.denoise is None and settings.tonemap == 'none'
    assert settings.every == 0 and settings.resident is False
    assert settings == PathTrace(outputs=('linear', 'srgb')) and hash(settings) == hash(PathTrace(outputs=['linear',
                                                                                                         'srgb']))
    denoised = PathTrace(denoise=Denoise())
    assert denoised.outputs == ('linear', 'srgb', 'denoised', 'denoised_srgb')


def test_pathtrace_outputs():
    chosen = PathTrace(outputs=['depth', 'linear', 'segmentation'])
    assert chosen.outputs == ('depth', 'linear', 'segmentation')
    assert chosen == PathTrace(outputs=('depth', 'linear', 'segmentation'))
    assert chosen != PathTrace(outputs=('linear', 'depth', 'segmentation'))
    assert PathTrace(outputs=iter(['albedo', 'normal'])).outputs == ('albedo', 'normal')
    every = PathTrace(outputs=OUTPUTS, denoise=Denoise())
    assert every.outputs == OUTPUTS
    assert PathTrace(outputs=('denoised',), denoise=Denoise(iterations=2)).outputs == ('denoised',)


def test_pathtrace_new_fields():
    image = PathImage(pixels((4, 8, 3), np.float32))
    override = PathLight(source='lamp', intensity=2)
    sun = PathLight.sun()
    chosen = PathTrace(environment=PathEnvironment(image=image), lights=[override, sun, sun, PathLight(source=0)],
                       cutout_layers=np.int64(0), denoise=Denoise(temporal=True), tonemap='filmic', every=np.int32(3),
                       resident=np.True_)
    assert chosen.lights == (override, sun, sun, PathLight(source=0)) and isinstance(chosen.lights, tuple)
    assert chosen.cutout_layers == 0 and type(chosen.cutout_layers) is int
    assert chosen.tonemap == 'filmic' and chosen.every == 3 and type(chosen.every) is int
    assert chosen.resident is True and chosen.denoise.temporal
    assert PathTrace(lights=(light for light in [sun])).lights == (sun,)
    same = PathTrace(environment=PathEnvironment(image=PathImage(pixels((4, 8, 3), np.float32))),
                     lights=(override, sun, sun, PathLight(source=0)), cutout_layers=0, denoise=Denoise(temporal=True),
                     tonemap='filmic', every=3, resident=True)
    assert same == chosen and hash(same) == hash(chosen) and len({same, chosen, PathTrace()}) == 2
    replaced = dataclasses.replace(chosen, spp=1)
    assert replaced.lights == chosen.lights and replaced.outputs == chosen.outputs
    assert replaced.environment == chosen.environment and replaced.denoise == chosen.denoise


@pytest.mark.parametrize('field,value,error', [
    ('environment', 'sky', TypeError), ('environment', PathMaterial(), TypeError),
    ('environment', (1, 1, 1), TypeError),
    ('lights', PathLight.sun(), TypeError), ('lights', 'sun', TypeError), ('lights', 5, TypeError),
    ('lights', [1], TypeError), ('lights', {0: PathLight(source=0)}, TypeError),
    ('lights', [PathLight(source=0, intensity=2), PathLight(source=0, color=(1, 0, 0))], ValueError),
    ('lights', [PathLight(source='lamp'), PathLight.sun(), PathLight(source='lamp')], ValueError),
    ('cutout_layers', -1, ValueError), ('cutout_layers', 1.5, TypeError), ('cutout_layers', True, TypeError),
    ('outputs', 'linear', TypeError), ('outputs', 5, TypeError), ('outputs', {'linear': 1}, TypeError),
    ('outputs', [], ValueError), ('outputs', ['linear', 'linear'], ValueError), ('outputs', ['beauty'], ValueError),
    ('outputs', [1], TypeError), ('outputs', ['denoised'], ValueError),
    ('outputs', ('linear', 'denoised_srgb'), ValueError),
    ('denoise', {'iterations': 2}, TypeError), ('denoise', True, TypeError),
    ('tonemap', 'aces', ValueError), ('tonemap', None, TypeError), ('tonemap', 1, TypeError),
    ('every', -1, ValueError), ('every', 1., TypeError), ('every', True, TypeError),
    ('resident', 1, TypeError), ('resident', 'yes', TypeError), ('resident', None, TypeError),
])
def test_pathtrace_rejects_new_fields(field, value, error):
    with pytest.raises(error, match='pathtrace'):
        PathTrace(**{field: value})


# Materials from the model


MATERIAL_ASSETS = '''
  <material name="paint" rgba=".2 .4 .6 1" specular=".3" shininess=".25" reflectance=".4" emission="2"/>
  <material name="pbr" rgba="1 1 1 1" metallic=".7" roughness=".35"/>
'''
MATERIAL_BODY = '''
  <geom name="plain" type="sphere" size=".1" rgba=".5 .25 .125 1"/>
  <geom name="painted" type="box" size=".1 .1 .1" pos="1 0 0" material="paint"/>
  <geom name="shiny" type="sphere" size=".1" pos="2 0 0" material="pbr"/>
'''


def test_decode_srgb():
    np.testing.assert_allclose(host.decode_srgb([0., .04045, .5, .25, 1.]),
                               [0., .04045 / 12.92, .21404114, .05087609, 1.], rtol=1e-6)
    np.testing.assert_array_equal(host.decode_srgb([-1., 2.]), [0., 1.])
    codes = np.arange(256) / 255
    np.testing.assert_array_equal(film.encode_srgb(host.decode_srgb(codes)), np.arange(256))


def test_material_from_model():
    mjm, m = build(MATERIAL_BODY, MATERIAL_ASSETS)
    scene = host.scene(m)
    assert scene.material.shape == (3, len(MATERIAL)) and scene.emission.shape == (3, 3)
    assert scene.material.dtype == m.dtype and scene.emission.dtype == m.dtype
    row = dict(zip(MATERIAL, scene.material[0], strict=True))
    np.testing.assert_allclose([row['red'], row['green'], row['blue']], srgb_to_linear(mjm.geom_rgba[0, :3]),
                               rtol=1e-6)
    np.testing.assert_allclose([row[name] for name in MATERIAL[3:]], [0, .5, .5, 0, 1.5, 0])
    np.testing.assert_array_equal(scene.emission[0], 0)
    paint = mjm.material('paint')
    np.testing.assert_allclose(scene.material[1, :3], srgb_to_linear(paint.rgba[:3]), rtol=1e-6)
    np.testing.assert_allclose(scene.material[1, 3], paint.reflectance, rtol=1e-6)
    np.testing.assert_allclose(scene.material[1, 4], (2 / (128 * paint.shininess + 2)) ** .25, rtol=1e-6)
    np.testing.assert_allclose(scene.material[1, 5:], [paint.specular[0], 0, 1.5, 0], rtol=1e-6)
    np.testing.assert_allclose(scene.emission[1], paint.emission * srgb_to_linear(paint.rgba[:3]), rtol=1e-6)
    np.testing.assert_allclose(scene.material[2, 3:5], [.7, .35], rtol=1e-6)
    scaled = host.scene(m, PathTrace(emission_scale=.5))
    np.testing.assert_allclose(scaled.emission[1], .5 * scene.emission[1], rtol=1e-6)
    assert not scene.material.flags.writeable and not scene.lights.color.flags.writeable


def test_material_overrides():
    _, m = build(MATERIAL_BODY, MATERIAL_ASSETS)
    settings = PathTrace(materials={
        0: PathMaterial(roughness=.9),
        'paint': PathMaterial(metallic=.1),
        ('geom', 'painted'): PathMaterial(metallic=1., base_color=(1, 0, 0)),
        ('geom', 2): PathMaterial.glass(1.3),
        ('geom', 'plain'): PathMaterial.emitter((3, 2, 1)),
    })
    scene = host.scene(m, settings)
    material = {name: scene.material[:, index] for index, name in enumerate(MATERIAL)}
    assert material['roughness'][1] == pytest.approx(.9) and material['metallic'][1] == pytest.approx(1.)
    np.testing.assert_allclose(scene.material[1, :3], [1, 0, 0])
    np.testing.assert_allclose(scene.emission[1], 2 * np.array([1, 0, 0]), rtol=1e-6)
    assert material['transmission'][2] == 1 and material['ior'][2] == pytest.approx(1.3)
    np.testing.assert_array_equal(scene.material[0, :3], 0)
    np.testing.assert_allclose(scene.emission[0], [3, 2, 1])
    assert scene.lights.geom_light[0] >= 0 and scene.lights.kind[scene.lights.geom_light[0]] == SPHERE


@pytest.mark.parametrize('key', ['nope', 7, ('geom', 'nope'), ('geom', 99)])
def test_unknown_material_key(key):
    _, m = build(MATERIAL_BODY, MATERIAL_ASSETS)
    with pytest.raises(ValueError, match='unknown material key'):
        host.scene(m, PathTrace(materials=[(key, PathMaterial(metallic=1.))]))


ALPHA_ASSETS = MATERIAL_ASSETS + '<material name="half" rgba="1 1 1 .5"/>'
ALPHA_BODY = MATERIAL_BODY + '''
  <geom name="veil" type="plane" size="1 1 .1" pos="0 0 3" material="half"/>
  <geom name="faint" type="sphere" size=".1" pos="3 0 0" rgba="1 1 1 .25"/>
  <geom name="hidden" type="plane" size="1 1 .1" pos="0 0 4" group="3"/>
'''


def test_material_new_columns_from_model():
    _, m = build(ALPHA_BODY, ALPHA_ASSETS)
    scene = host.scene(m)
    ngeom = 6
    np.testing.assert_array_equal(scene.material[:, MATERIAL.index('transmission_roughness')], 0)
    np.testing.assert_allclose(scene.alpha, [1, 1, 1, .5, .25, 1], rtol=1e-6)
    np.testing.assert_array_equal(scene.alpha_cutoff, 0)
    np.testing.assert_array_equal(scene.normal_scale, 1)
    assert not scene.cutout.any() and scene.cutout.dtype == bool
    for name in ('alpha', 'alpha_cutoff', 'normal_scale'):
        value = getattr(scene, name)
        assert value.shape == (ngeom,) and value.dtype == m.dtype and not value.flags.writeable
    assert scene.cutout.shape == (ngeom,) and not scene.cutout.flags.writeable


def test_material_new_overrides():
    _, m = build(ALPHA_BODY, ALPHA_ASSETS)
    settings = PathTrace(materials={
        'paint': PathMaterial(emission_strength=3, transmission_roughness=.4),
        ('geom', 'painted'): PathMaterial(alpha=.75, normal_scale=-.5),
        ('geom', 'shiny'): PathMaterial(emission=(1, 2, 3), emission_strength=2, alpha_cutoff=.5),
        'half': PathMaterial(alpha_cutoff=.25),
        ('geom', 'hidden'): PathMaterial(alpha_cutoff=.5),
        ('geom', 'plain'): PathMaterial.glass(1.4, roughness=.3),
    })
    base = host.scene(m)
    scene = host.scene(m, settings)
    column = {name: index for index, name in enumerate(MATERIAL)}
    np.testing.assert_allclose(scene.emission[1], 3 * base.emission[1], rtol=1e-6)
    assert scene.material[1, column['transmission_roughness']] == pytest.approx(.4)
    assert scene.alpha[1] == pytest.approx(.75) and scene.normal_scale[1] == pytest.approx(-.5)
    np.testing.assert_allclose(scene.emission[2], [2, 4, 6])
    assert scene.alpha_cutoff[2] == pytest.approx(.5) and scene.cutout[2]
    assert scene.alpha[3] == pytest.approx(.5) and scene.alpha_cutoff[3] == pytest.approx(.25) and scene.cutout[3]
    assert scene.alpha_cutoff[5] == pytest.approx(.5) and not scene.visible[5] and not scene.cutout[5]
    np.testing.assert_array_equal(scene.cutout, [False, False, True, True, False, False])
    np.testing.assert_allclose(scene.material[0, column['transmission']:], [1, 1.4, .3])
    np.testing.assert_allclose(scene.material[:, :8][3:], base.material[:, :8][3:])
    light = scene.lights.geom_light[2]
    assert light >= 0 and scene.lights.kind[light] == SPHERE
    np.testing.assert_allclose(scene.lights.color[light], [2, 4, 6])


def test_emission_strength_without_emission_stays_dark():
    _, m = build(ALPHA_BODY, ALPHA_ASSETS)
    scene = host.scene(m, PathTrace(materials={'pbr': PathMaterial(emission_strength=10)}))
    np.testing.assert_array_equal(scene.emission[2], 0)
    assert scene.lights.geom_light[2] == -1


# Lights and emitters


LIGHT_ASSETS = '<material name="glow" rgba="1 .5 .25 1" emission="4"/>'
LIGHT_BODY = '''
  <light name="lamp" type="point" pos="0 0 3" diffuse=".5 .5 .5"/>
  <light name="spot" type="spot" pos="0 0 3" dir="0 0 -1" cutoff="30" exponent="2" diffuse="1 0 0" castshadow="false"/>
  <light name="sun" type="directional" dir="0 0 -1" diffuse=".2 .3 .4"/>
  <light name="off" type="point" pos="0 0 1" active="false"/>
  <geom name="ball" type="sphere" size=".25" pos="0 0 1" material="glow"/>
  <geom name="panel" type="plane" size=".5 .25 .1" pos="0 0 2" material="glow"/>
  <geom name="block" type="box" size=".1 .2 .3" pos="1 0 1" material="glow"/>
  <geom name="pill" type="capsule" size=".1 .2" pos="2 0 1" material="glow"/>
  <geom name="floor" type="plane" size="0 0 1" material="glow"/>
  <geom name="dark" type="box" size=".1 .1 .1" pos="3 0 1"/>
'''


def test_lights_and_emitters():
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    lights = host.scene(m).lights
    np.testing.assert_array_equal(lights.kind, [POINT, SPOT, DIRECTIONAL, SPHERE, RECT, BOX])
    np.testing.assert_array_equal(lights.source, [0, 1, 2, 0, 1, 2])
    np.testing.assert_array_equal(lights.geom_light, [3, 4, 5, -1, -1, -1])
    assert lights.kind.dtype == np.int32 and lights.source.dtype == np.int32 and lights.geom_light.dtype == np.int32
    gain = np.where(mjm.light_intensity[:3] > 0, mjm.light_intensity[:3], 1)
    np.testing.assert_allclose(lights.color[:3], mjm.light_diffuse[:3] * gain[:, None], rtol=1e-6)
    glow = 4 * srgb_to_linear([1, .5, .25])
    np.testing.assert_allclose(lights.color[3:], np.tile(glow, (3, 1)), rtol=1e-6)
    np.testing.assert_allclose(lights.size[3:], [[.25, 0, 0], [.5, .25, 0], [.1, .2, .3]], rtol=1e-6)
    np.testing.assert_array_equal(lights.size[:3], 0)
    np.testing.assert_allclose(lights.area, [0, 0, 0, 4 * np.pi * .25**2, 4 * .5 * .25, 8 * (.02 + .06 + .03)],
                               rtol=1e-6)
    np.testing.assert_allclose(lights.cos_cutoff[1], np.cos(np.radians(30)), rtol=1e-6)
    np.testing.assert_allclose(lights.exponent[1], 2)
    np.testing.assert_array_equal(lights.castshadow, [True, False, True, True, True, True])
    doubled = host.scene(m, PathTrace(light_scale=2)).lights
    np.testing.assert_allclose(doubled.color[:3], 2 * lights.color[:3], rtol=1e-6)
    np.testing.assert_allclose(doubled.color[3:], lights.color[3:], rtol=1e-6)


def test_textured_and_cut_emitters_are_not_sampled():
    """Emitters with an emission texture or an alpha cutout stay out of the light list (BSDF sampling finds
    them); an emitter whose constant alpha passes its cutoff stays a light."""
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    glow = PathImage(np.full((1, 2, 3), .5, np.float32), srgb=False)
    settings = PathTrace(materials={('geom', 'panel'): PathMaterial(emission_texture=glow),
                                    ('geom', 'ball'): PathMaterial(alpha=.25, alpha_cutoff=.5),
                                    ('geom', 'block'): PathMaterial(alpha_cutoff=.5)})
    scene = host.scene(m, settings)
    lights = scene.lights
    ball, panel, block = (mjm.geom(name).id for name in ('ball', 'panel', 'block'))
    assert scene.emission_texture[panel] >= 0 and scene.cutout[ball] and scene.cutout[block]
    np.testing.assert_array_equal(lights.kind, [POINT, SPOT, DIRECTIONAL, BOX])
    assert lights.geom_light[ball] == -1 and lights.geom_light[panel] == -1
    assert lights.geom_light[block] == 3 and lights.source[3] == block
    # a cutout texture on the panel also keeps it out
    mask = PathImage(np.ones((1, 2, 3), np.float32), srgb=False)
    cut = host.scene(m, PathTrace(materials={('geom', 'panel'): PathMaterial.cutout(mask, .5)}))
    assert cut.alpha_texture[panel] >= 0 and cut.lights.geom_light[panel] == -1
    np.testing.assert_array_equal(cut.lights.kind, [POINT, SPOT, DIRECTIONAL, SPHERE, BOX])


def test_no_lights():
    _, m = build('<geom type="sphere" size=".1"/>')
    lights = host.scene(m).lights
    assert lights.kind.shape == (0,) and lights.color.shape == (0, 3) and lights.size.shape == (0, 3)
    np.testing.assert_array_equal(lights.geom_light, [-1])
    position, axes = host.light_frames(host.scene(m), np.zeros((2, 1, 3)), np.tile(np.eye(3), (2, 1, 1, 1)),
                                       np.zeros((2, 0, 3)), np.zeros((2, 0, 3)))
    assert position.shape == (2, 0, 3) and axes.shape == (2, 0, 3, 3)


def test_too_many_lights():
    body = ''.join(f'<geom type="sphere" size=".05" pos="{index} 0 0" rgba="1 1 1 1" material="glow"/>'
                   for index in range(MAX_LIGHTS + 1))
    _, m = build(body, LIGHT_ASSETS)
    with pytest.raises(ValueError, match='MAX_LIGHTS'):
        host.scene(m)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('flat', [False, True])
def test_light_frames(dtype, flat):
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    scene = host.scene(m)
    rng = np.random.default_rng(3)
    nenv = 2
    geom_xpos = rng.normal(size=(nenv, mjm.ngeom, 3)).astype(dtype)
    geom_xmat = rng.normal(size=(nenv, mjm.ngeom, 3, 3)).astype(dtype)
    light_xpos = rng.normal(size=(nenv, mjm.nlight, 3)).astype(dtype)
    light_xdir = 3 * rng.normal(size=(nenv, mjm.nlight, 3)).astype(dtype)
    position, axes = host.light_frames(scene, geom_xpos, geom_xmat.reshape(nenv, mjm.ngeom, 9) if flat else geom_xmat,
                                       light_xpos, light_xdir)
    count = len(scene.lights.kind)
    assert position.shape == (nenv, count, 3) and axes.shape == (nenv, count, 3, 3)
    assert position.dtype == dtype and axes.dtype == dtype
    model = scene.lights.kind <= POINT
    source = scene.lights.source
    np.testing.assert_array_equal(position[:, model], light_xpos[:, source[model]])
    np.testing.assert_array_equal(axes[:, model, :, :2], 0)
    direction = light_xdir[:, source[model]]
    expected = direction / np.linalg.norm(direction, axis=-1, keepdims=True)
    np.testing.assert_allclose(axes[:, model][..., 2], expected, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(axes[:, model][..., 2], axis=-1), 1, rtol=1e-5)
    np.testing.assert_array_equal(position[:, ~model], geom_xpos[:, source[~model]])
    np.testing.assert_array_equal(axes[:, ~model], geom_xmat[:, source[~model]])


def test_light_frames_rejects_shapes():
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    scene = host.scene(m)
    poses = np.zeros((1, mjm.ngeom, 3)), np.zeros((1, mjm.ngeom, 3, 3))
    with pytest.raises(ValueError, match='geom_xpos'):
        host.light_frames(scene, np.zeros((1, 2, 3)), poses[1], np.zeros((1, 4, 3)), np.zeros((1, 4, 3)))
    with pytest.raises(ValueError, match='light_xpos'):
        host.light_frames(scene, *poses, np.zeros((1, 1, 3)), np.zeros((1, 4, 3)))


def test_lights_new_fields_of_model_lights():
    _, m = build(LIGHT_BODY, LIGHT_ASSETS)
    scene = host.scene(m)
    lights = scene.lights
    count = len(lights.kind)
    assert count == 6 and scene.environment is None
    np.testing.assert_array_equal(lights.cos_angle, 1)
    assert lights.fixed.dtype == bool and not lights.fixed.any()
    np.testing.assert_array_equal(lights.fixed_pos, np.zeros((count, 3)))
    np.testing.assert_array_equal(lights.fixed_axes, np.zeros((count, 3, 3)))
    assert lights.cos_angle.dtype == m.dtype and lights.fixed_pos.dtype == m.dtype
    assert lights.fixed_axes.dtype == m.dtype and not lights.fixed_axes.flags.writeable


def test_model_light_overrides():
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    settings = PathTrace(light_scale=2, lights=[
        PathLight(source='lamp', color=(1, 0, 0), intensity=3),
        PathLight(source=1, kind='spot', cutoff=60, exponent=0, castshadow=True),
        PathLight(source='sun', angle=2),
        PathLight(source='off', intensity=5),
    ])
    lights = host.scene(m, settings).lights
    plain = host.scene(m, PathTrace(light_scale=2)).lights
    np.testing.assert_array_equal(lights.kind, [POINT, SPOT, SUN, SPHERE, RECT, BOX])
    np.testing.assert_array_equal(lights.source, [0, 1, 2, 0, 1, 2])
    np.testing.assert_allclose(lights.color[0], [6, 0, 0])
    np.testing.assert_allclose(lights.cos_cutoff[1], np.cos(np.radians(60)), rtol=1e-6)
    assert lights.exponent[1] == 0 and lights.castshadow[1]
    np.testing.assert_allclose(lights.color[1:], plain.color[1:], rtol=1e-6)
    np.testing.assert_allclose(lights.cos_angle, [1, 1, np.cos(np.radians(1)), 1, 1, 1], rtol=1e-6)
    np.testing.assert_allclose(lights.cos_cutoff[2], plain.cos_cutoff[2], rtol=1e-6)
    assert lights.size[2].tolist() == [0, 0, 0] and lights.area[2] == 0 and not lights.fixed.any()
    gain = mjm.light_intensity[2] if mjm.light_intensity[2] > 0 else 1
    np.testing.assert_allclose(lights.color[2], 2 * gain * mjm.light_diffuse[2], rtol=1e-6)
    by_name = host.scene(m, PathTrace(lights=[PathLight(source='lamp', intensity=0)])).lights
    np.testing.assert_array_equal(by_name.color[0], 0)


def test_world_lights_and_environment():
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    environment = PathEnvironment(color=(.5, .25, 1), strength=2, rotation=30)
    world = [
        PathLight.point((1, 2, 3), intensity=(2, 2, 2)),
        PathLight.sun((0, 1, -1), irradiance=3, angle=1),
        PathLight.spot((0, 0, 4), (0, 0, -1), intensity=4, cutoff=30, exponent=2),
        PathLight(kind='directional', direction=(1, 0, 0), color=(1, .5, .25), intensity=2, castshadow=False),
    ]
    scene = host.scene(m, PathTrace(lights=world, environment=environment, light_scale=5))
    lights = scene.lights
    plain = host.scene(m).lights
    np.testing.assert_array_equal(lights.kind, [POINT, SPOT, DIRECTIONAL, POINT, SUN, SPOT, DIRECTIONAL, SPHERE,
                                                RECT, BOX, ENVIRONMENT])
    np.testing.assert_array_equal(lights.source, [0, 1, 2, -1, -1, -1, -1, 0, 1, 2, -1])
    np.testing.assert_array_equal(lights.fixed, [False] * 3 + [True] * 4 + [False] * 4)
    np.testing.assert_array_equal(lights.geom_light[:3], [7, 8, 9])
    np.testing.assert_allclose(lights.color[:3], 5 * plain.color[:3], rtol=1e-6)
    np.testing.assert_allclose(lights.color[3:7], [[2, 2, 2], [3, 3, 3], [4, 4, 4], [2, 1, .5]])
    np.testing.assert_allclose(lights.color[7:10], plain.color[3:], rtol=1e-6)
    np.testing.assert_allclose(lights.fixed_pos[3:7], [[1, 2, 3], [0, 0, 0], [0, 0, 4], [0, 0, 0]])
    np.testing.assert_array_equal(lights.fixed_axes[3], 0)
    np.testing.assert_array_equal(lights.fixed_axes[4:7, :, :2], 0)
    np.testing.assert_allclose(lights.fixed_axes[4:7, :, 2], [[0, 2**-.5, -2**-.5], [0, 0, -1], [1, 0, 0]],
                               atol=1e-12)
    np.testing.assert_allclose(lights.cos_angle, [1] * 4 + [np.cos(np.radians(.5))] + [1] * 6, rtol=1e-12)
    np.testing.assert_allclose(lights.cos_cutoff[3:7], [-1, -1, np.cos(np.radians(30)), -1], rtol=1e-6)
    np.testing.assert_allclose(lights.exponent[3:7], [0, 0, 2, 0])
    np.testing.assert_array_equal(lights.castshadow[3:], [True, True, True, False, True, True, True, True])
    np.testing.assert_array_equal(lights.size[3:7], 0)
    np.testing.assert_array_equal(lights.area[3:7], 0)
    env = len(lights.kind) - 1
    np.testing.assert_array_equal(lights.color[env], [1, 1, 1])
    assert lights.size[env].tolist() == [0, 0, 0] and lights.area[env] == 0 and lights.cos_cutoff[env] == -1
    assert lights.exponent[env] == 0 and not lights.fixed[env]
    np.testing.assert_array_equal(lights.fixed_pos[env], 0)
    angle = np.radians(30)
    rotation = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    np.testing.assert_allclose(lights.fixed_axes[env], rotation, atol=1e-12)
    table = environment_host.table(environment)
    assert scene.environment is not None
    for name in ('image', 'axes', 'row_cdf', 'col_cdf', 'density'):
        np.testing.assert_array_equal(getattr(scene.environment, name), getattr(table, name))
    assert len(lights.kind) == 11 and mjm.nlight == 4


def test_environment_without_other_lights():
    _, m = build('<geom type="sphere" size=".1"/>')
    scene = host.scene(m, PathTrace(environment=PathEnvironment()))
    np.testing.assert_array_equal(scene.lights.kind, [ENVIRONMENT])
    np.testing.assert_array_equal(scene.lights.geom_light, [-1])
    position, axes = host.light_frames(scene, np.zeros((2, 1, 3)), np.tile(np.eye(3), (2, 1, 1, 1)),
                                       np.zeros((2, 0, 3)), np.zeros((2, 0, 3)))
    np.testing.assert_array_equal(position, 0)
    np.testing.assert_allclose(axes, np.tile(np.eye(3), (2, 1, 1, 1)), atol=1e-12)


@pytest.mark.parametrize('lights', [
    [PathLight(source='nope')],
    [PathLight(source=9)],
    [PathLight(source=0, intensity=2), PathLight(source='lamp', color=(1, 0, 0))],
    [PathLight(source='lamp', kind='spot')],
    [PathLight(source='sun', kind='point')],
    [PathLight(source='lamp', angle=1)],
    [PathLight(source='spot', angle=1)],
    [PathLight(source='lamp', cutoff=20)],
    [PathLight(source='sun', exponent=1)],
])
def test_light_override_refusals(lights):
    _, m = build(LIGHT_BODY, LIGHT_ASSETS)
    with pytest.raises(ValueError, match='pathtrace'):
        host.scene(m, PathTrace(lights=lights))


def test_light_override_without_model_lights():
    _, m = build('<geom type="sphere" size=".1"/>')
    with pytest.raises(ValueError, match='unknown light override'):
        host.scene(m, PathTrace(lights=[PathLight(source=0, intensity=2)]))


def test_max_lights_counts_world_lights_and_environment():
    body = ''.join(f'<geom type="sphere" size=".05" pos="{index} 0 0" material="glow"/>'
                   for index in range(MAX_LIGHTS))
    _, m = build(body, LIGHT_ASSETS)
    assert len(host.scene(m).lights.kind) == MAX_LIGHTS
    for settings in (PathTrace(environment=PathEnvironment()), PathTrace(lights=[PathLight.sun()])):
        with pytest.raises(ValueError, match='MAX_LIGHTS'):
            host.scene(m, settings)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_light_frames_world_lights_and_environment(dtype):
    mjm, m = build(LIGHT_BODY, LIGHT_ASSETS)
    settings = PathTrace(lights=[PathLight(source='sun', angle=1), PathLight.point((1, 2, 3)),
                                 PathLight.sun((1, 0, -1), angle=2)],
                         environment=PathEnvironment(rotation=-60))
    scene = host.scene(m, settings)
    lights = scene.lights
    rng = np.random.default_rng(5)
    nenv = 3
    geom_xpos = rng.normal(size=(nenv, mjm.ngeom, 3)).astype(dtype)
    geom_xmat = rng.normal(size=(nenv, mjm.ngeom, 3, 3)).astype(dtype)
    light_xpos = rng.normal(size=(nenv, mjm.nlight, 3)).astype(dtype)
    light_xdir = 2 * rng.normal(size=(nenv, mjm.nlight, 3)).astype(dtype)
    position, axes = host.light_frames(scene, geom_xpos, geom_xmat, light_xpos, light_xdir)
    assert position.dtype == dtype and axes.dtype == dtype
    np.testing.assert_array_equal(lights.kind, [POINT, SPOT, SUN, POINT, SUN, SPHERE, RECT, BOX, ENVIRONMENT])
    model = slice(0, 3)  # a slice, not an index array: axes[:, array, :, 2] would move the light axis first
    np.testing.assert_array_equal(position[:, model], light_xpos[:, :3])
    direction = light_xdir[:, :3] / np.linalg.norm(light_xdir[:, :3], axis=-1, keepdims=True)
    np.testing.assert_allclose(axes[:, model, :, 2], direction, rtol=1e-5)
    np.testing.assert_array_equal(axes[:, model, :, :2], 0)
    fixed = [3, 4]
    np.testing.assert_allclose(position[:, fixed], np.broadcast_to(lights.fixed_pos[fixed], (nenv, 2, 3)))
    np.testing.assert_allclose(axes[:, fixed], np.broadcast_to(lights.fixed_axes[fixed], (nenv, 2, 3, 3)))
    np.testing.assert_allclose(position[:, 3], np.tile([1, 2, 3], (nenv, 1)))
    np.testing.assert_allclose(axes[:, 4, :, 2], np.tile([2**-.5, 0, -2**-.5], (nenv, 1)), rtol=1e-6)
    emitters = [5, 6, 7]
    np.testing.assert_array_equal(position[:, emitters], geom_xpos[:, :3])
    np.testing.assert_array_equal(axes[:, emitters], geom_xmat[:, :3])
    angle = np.radians(-60)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    np.testing.assert_array_equal(position[:, 8], 0)
    np.testing.assert_allclose(axes[:, 8], np.broadcast_to(rotation, (nenv, 3, 3)), rtol=1e-6, atol=1e-7)


# Meshes and tiles


def mesh_model(lat=8, lon=16, instances=1):
    vertex, face, count = uv_sphere(lat, lon)
    assets = f'''
      <mesh name="ball" vertex="{vertex}" face="{face}"/>
      <mesh name="octahedron" vertex="1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1"
            face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"/>
    '''
    body = ''.join(f'<geom type="mesh" mesh="ball" pos="{3 * index} 0 1"/>' for index in range(instances))
    body += '<geom type="mesh" mesh="octahedron" pos="0 2 1" euler="0 0 30"/><geom type="plane" size="5 5 .1"/>'
    mjm, m = build(body, assets)
    return mjm, m, count


def test_tiles_cover_every_face_once():
    mjm, m, count = mesh_model()
    scene = host.scene(m)
    ball = mesh_id(mjm, 'ball')
    start = int(mjm.mesh_faceadr[ball])
    assert int(mjm.mesh_facenum[ball]) == count
    ntile = -(-count // TILE)
    np.testing.assert_array_equal(scene.mesh_geoms, [0, 1])
    np.testing.assert_array_equal(scene.mesh_ids, [ball, mesh_id(mjm, 'octahedron')])
    np.testing.assert_array_equal(scene.instance_start, [0, ntile, ntile + 1])
    np.testing.assert_array_equal(scene.tile_instance, [0] * ntile + [1])
    assert scene.tile_face.shape == (ntile + 1, TILE) and scene.tile_coef.shape == (ntile + 1, 10, 5 * TILE)
    assert scene.tile_face.dtype == np.int32 and scene.tile_table.dtype == np.int32
    faces = scene.tile_face[scene.tile_table[:ntile]]
    np.testing.assert_array_equal(np.sort(faces[faces >= 0]), np.arange(start, start + count))
    assert (faces >= 0).sum(axis=1).tolist() == [TILE] * (ntile - 1) + [count - TILE * (ntile - 1)]
    np.testing.assert_array_equal(faces[-1, count - TILE * (ntile - 1):], -1)


def test_tile_bounds_contain_their_faces():
    _, m, _ = mesh_model()
    scene = host.scene(m)
    for tile in range(len(scene.tile_table)):
        faces = scene.tile_face[scene.tile_table[tile]]
        corners = scene.corner_vertex[faces[faces >= 0]].reshape(-1, 3)
        low, high = scene.tile_aabb[tile]
        assert np.all(corners >= low) and np.all(corners <= high)
        mesh_low, mesh_high = scene.mesh_aabb[scene.tile_instance[tile]]
        assert np.all(low >= mesh_low) and np.all(high <= mesh_high)
    assert np.all(scene.mesh_aabb[:, 0] < scene.mesh_aabb[:, 1])


def test_tile_tables_match_mesh_coefficients():
    mjm, m, _ = mesh_model()
    scene = host.scene(m)
    for table in range(len(scene.tile_face)):
        faces = scene.tile_face[table]
        coef = scene.tile_coef[table].reshape(10, TILE, 5)
        np.testing.assert_array_equal(coef[:, faces < 0], 0)
        real = np.flatnonzero(faces >= 0)
        mesh = int(np.searchsorted(mjm.mesh_faceadr, faces[real[0]], side='right') - 1)
        source = mesh_coef(m, mesh).reshape(10, -1, 5)
        np.testing.assert_array_equal(coef[:, real], source[:, faces[real] - mjm.mesh_faceadr[mesh]])


def test_instances_share_tile_tables():
    _, m, count = mesh_model(instances=2)
    scene = host.scene(m)
    ntile = -(-count // TILE)
    assert len(scene.tile_face) == ntile + 1
    np.testing.assert_array_equal(scene.instance_start, [0, ntile, 2 * ntile, 2 * ntile + 1])
    np.testing.assert_array_equal(scene.tile_table[:ntile], scene.tile_table[ntile:2 * ntile])
    np.testing.assert_array_equal(scene.tile_aabb[:ntile], scene.tile_aabb[ntile:2 * ntile])


def test_face_corners():
    mjm, m, _ = mesh_model()
    scene = host.scene(m)
    assert scene.corner_vertex.shape == (mjm.nmeshface, 3, 3) and scene.corner_uv.shape == (mjm.nmeshface, 3, 2)
    octahedron = mesh_id(mjm, 'octahedron')
    start, count = int(mjm.mesh_faceadr[octahedron]), int(mjm.mesh_facenum[octahedron])
    faces = slice(start, start + count)
    expected = mjm.mesh_vert[mjm.mesh_vertadr[octahedron] + mjm.mesh_face[faces]]
    np.testing.assert_allclose(scene.corner_vertex[faces], expected, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(scene.corner_normal, axis=-1), 1, rtol=1e-5)
    np.testing.assert_array_equal(scene.corner_uv, 0)
    vertices = scene.corner_vertex[faces]
    geometric = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    assert np.all(np.einsum('fi,fki->fk', geometric, scene.corner_normal[faces]) > 0)


TANGENT_ASSETS = '''
  <mesh name="tetra" vertex="0 0 0  1 0 0  0 1 0  0 0 1" texcoord="0 0  1 0  0 1  .5 .5"
        face="0 2 1  0 1 3  0 3 2  1 2 3"/>
  <mesh name="flat_uv" vertex="0 0 0  1 0 0  0 1 0  0 0 1" texcoord="0 0  0 0  0 0  0 0"
        face="0 2 1  0 1 3  0 3 2  1 2 3"/>
  <mesh name="octahedron" vertex="1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1"
        face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"/>
'''
TANGENT_BODY = '''
  <geom name="tetra" type="mesh" mesh="tetra" pos="0 0 1"/>
  <geom name="flat_uv" type="mesh" mesh="flat_uv" pos="2 0 1"/>
  <geom name="octahedron" type="mesh" mesh="octahedron" pos="4 0 1"/>
'''


def mesh_faces(mjm, name):
    mesh = mesh_id(mjm, name)
    start = int(mjm.mesh_faceadr[mesh])
    return np.arange(start, start + int(mjm.mesh_facenum[mesh]))


def test_face_tangents():
    """Columns 0..2: the unit tangent along increasing u (zero without usable texture coordinates); column 3: the
    handedness, -1 on the tetrahedron face whose texture coordinates are mirrored, +1 on every other face."""
    mjm, m = build(TANGENT_BODY, TANGENT_ASSETS)
    scene = host.scene(m)
    tangent = scene.face_tangent
    assert tangent.shape == (mjm.nmeshface, 4) and tangent.dtype == m.dtype and not tangent.flags.writeable
    nonzero = mirrored = 0
    for face in mesh_faces(mjm, 'tetra'):
        vertex, uv, t = scene.corner_vertex[face], scene.corner_uv[face], tangent[face, :3]
        edges = np.stack([vertex[1] - vertex[0], vertex[2] - vertex[0]])
        steps = np.stack([uv[1] - uv[0], uv[2] - uv[0]])
        r = np.linalg.det(steps)
        if abs(r) < 1e-9:
            np.testing.assert_array_equal(t, 0)
            assert tangent[face, 3] == 1
            continue
        nonzero += 1
        assert np.linalg.norm(t) == pytest.approx(1, abs=1e-6)
        weights = np.linalg.lstsq(edges.T, t, rcond=None)[0]
        np.testing.assert_allclose(edges.T @ weights, t, atol=1e-6)
        step = weights @ steps
        assert step[0] > 0 and abs(step[1]) < 1e-6
        # The texture frame (T, B) is right-handed about the winding normal exactly when r > 0.
        assert tangent[face, 3] == (-1 if r < 0 else 1)
        mirrored += r < 0
    assert nonzero == 3
    # Face "0 2 1" runs u and v the other way round about its winding normal.
    assert mirrored == 1
    for name in ('flat_uv', 'octahedron'):
        np.testing.assert_array_equal(tangent[mesh_faces(mjm, name), :3], 0)
        np.testing.assert_array_equal(tangent[mesh_faces(mjm, name), 3], 1)


def test_face_tangent_handedness_from_texture_coordinates():
    """``_face_tangents`` on a face and its mirror image in texture space: the same tangent, the opposite sign.

    Swapping v to 1 - v keeps the tangent along increasing u and flips ``r``; a degenerate face gives a zero
    tangent and +1.
    """
    vertices = np.array([[[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]]] * 3)
    uv = np.array([[[0., 0.], [1., 0.], [0., 1.]], [[0., 1.], [1., 1.], [0., 0.]], [[0., 0.], [0., 0.], [0., 0.]]])
    tangent = host._face_tangents(vertices, uv)
    assert tangent.shape == (3, 4)
    np.testing.assert_allclose(tangent[:2, :3], [[1., 0., 0.], [1., 0., 0.]], atol=1e-15)
    np.testing.assert_array_equal(tangent[:, 3], [1., -1., 1.])
    np.testing.assert_array_equal(tangent[2, :3], 0)


# Visibility, primitives and refusals


def test_visibility_and_primitives():
    body = '''
      <geom name="floor" type="plane" size="1 1 .1"/>
      <geom name="hidden_group" type="sphere" size=".1" group="3"/>
      <geom name="clear_material" type="box" size=".1 .1 .1" material="clear"/>
      <geom name="clear_rgba" type="sphere" size=".1" rgba="1 1 1 0"/>
      <geom name="pill" type="capsule" size=".1 .2"/>
      <geom name="egg" type="ellipsoid" size=".1 .2 .3"/>
      <geom name="can" type="cylinder" size=".1 .2"/>
      <geom name="ball" type="sphere" size=".1"/>
    '''
    _, m = build(body, '<material name="clear" rgba="1 1 1 0"/>')
    scene = host.scene(m, PathTrace(geomgroup=None))
    np.testing.assert_array_equal(scene.visible, [True, True, False, False, True, True, True, True])
    kinds = [kind for kind, _ in scene.primitives]
    assert kinds == [GeomType.PLANE, GeomType.SPHERE, GeomType.CAPSULE, GeomType.ELLIPSOID, GeomType.CYLINDER]
    groups = {kind: ids.tolist() for kind, ids in scene.primitives}
    assert groups[GeomType.SPHERE] == [1, 7] and groups[GeomType.PLANE] == [0]
    assert all(ids.dtype == np.int32 for _, ids in scene.primitives)
    for settings in (PathTrace(), PathTrace(geomgroup=(1, 1, 1, 0, 1, 1))):
        filtered = host.scene(m, settings)
        assert not filtered.visible[1]
        assert dict((k, v.tolist()) for k, v in filtered.primitives)[GeomType.SPHERE] == [7]
    assert scene.mesh_geoms.shape == (0,) and scene.instance_start.tolist() == [0]
    assert scene.tile_coef.shape == (0, 10, 5 * TILE) and scene.tile_face.shape == (0, TILE)
    assert scene.tile_aabb.shape == (0, 2, 3) and scene.mesh_aabb.shape == (0, 2, 3)
    assert scene.geom_type.tolist() == m.geom_type.tolist() and scene.geom_size.shape == (8, 3)
    assert scene.epsilon == pytest.approx(1e-4 * max(float(m.stat['extent']), 1.))


HFIELD_ASSETS = '<hfield name="ground" size="1 1 .1 .1" nrow="2" ncol="2"/>'
HFIELD_BODY = '<geom name="terrain" type="hfield" hfield="ground" group="3"/><geom type="sphere" size=".1"/>'


def test_refuses_visible_heightfields():
    _, m = build(HFIELD_BODY, HFIELD_ASSETS)
    with pytest.raises(NotImplementedError, match='heightfield.*terrain'):
        host.scene(m, PathTrace(geomgroup=None))
    for settings in (PathTrace(), PathTrace(geomgroup=(1, 1, 1, 0, 1, 1))):
        scene = host.scene(m, settings)
        assert not scene.visible[0] and scene.visible[1]


def test_refuses_cameras_of_different_resolutions():
    _, m = build('<camera name="other" pos="0 4 1" resolution="8 6"/><geom type="sphere" size=".1"/>')
    assert host.resolution(m) == (8, 6)
    mixed = dataclasses.replace(m, arrays={**m.arrays, 'cam_resolution': np.array([[8, 6], [6, 8]])})
    with pytest.raises(ValueError, match='same resolution'):
        host.scene(mixed)
    empty = dataclasses.replace(m, arrays={**m.arrays, 'cam_resolution': np.array([[8, 0], [8, 0]])})
    with pytest.raises(ValueError, match='positive'):
        host.scene(empty)


def test_refuses_models_without_cameras():
    _, m = build('<geom type="sphere" size=".1"/>', camera=False)
    with pytest.raises(ValueError, match='no camera'):
        host.scene(m)


def test_refuses_missing_lens_camera():
    _, m = build('<geom type="sphere" size=".1"/>')
    with pytest.raises(ValueError, match='lens camera'):
        host.scene(m, PathTrace(lenses={1: Lens('fisheye', 1.)}))


def test_rejects_settings_type():
    _, m = build('<geom type="sphere" size=".1"/>')
    with pytest.raises(TypeError, match='PathTrace'):
        host.scene(m, {'spp': 1})


def test_scene_cache():
    _, m = build(MATERIAL_BODY, MATERIAL_ASSETS)
    first = host.scene(m, PathTrace(spp=1))
    assert host.scene(m, PathTrace(spp=1)) is first
    other = host.scene(m, PathTrace(spp=2, bounces=1))
    assert other.settings == PathTrace(spp=2, bounces=1) and other.material is first.material
    assert other.key == first.key
    changed = host.scene(m, PathTrace(emission_scale=2))
    assert changed.key != first.key and changed.emission is not first.emission


def test_scene_cache_environment_and_lights():
    _, m = build(LIGHT_BODY, LIGHT_ASSETS)
    plain = host.scene(m)
    first = host.scene(m, PathTrace(environment=PathEnvironment(image=PathImage(pixels((4, 8, 3), np.float32)))))
    same = host.scene(m, PathTrace(spp=2, environment=PathEnvironment(image=PathImage(pixels((4, 8, 3),
                                                                                             np.float32)))))
    assert same.key == first.key and same.environment is first.environment and same.lights is first.lights
    assert first.key != plain.key and plain.environment is None
    other = host.scene(m, PathTrace(environment=PathEnvironment(strength=2)))
    assert other.key != first.key and other.environment is not first.environment
    lit = host.scene(m, PathTrace(lights=[PathLight.sun()]))
    assert lit.key != plain.key and len(lit.lights.kind) == len(plain.lights.kind) + 1
    assert host.scene(m, PathTrace(lights=(PathLight.sun(),))).lights is lit.lights
    shaded = host.scene(m, PathTrace(cutout_layers=1, tonemap='filmic', denoise=Denoise(), every=2))
    assert shaded.key == plain.key and shaded.material is plain.material and shaded.lights is plain.lights


# Textures


TEXTURE_ASSETS = '''
  <texture name="checker" type="2d" builtin="checker" width="8" height="8" rgb1="1 1 1" rgb2="0 0 0"/>
  <material name="tiles" texture="checker" texrepeat="3 2" texuniform="true"/>
'''
TEXTURE_BODY = '''
  <geom name="floor" type="plane" size="1 1 .1" material="tiles"/>
  <geom name="ball" type="sphere" size=".1" material="tiles"/>
  <geom name="plain" type="plane" size="1 1 .1" pos="0 0 1"/>
'''


def test_textures():
    _, m = build(TEXTURE_BODY, TEXTURE_ASSETS)
    scene = host.scene(m)
    np.testing.assert_array_equal(scene.texture, [0, -1, -1])
    assert len(scene.textures) == 1
    image = scene.textures[0]
    assert image.shape == (8, 8, 3) and image.dtype == np.float32 and not image.flags.writeable
    assert image.max() == 1 and image.min() == 0
    mjm, _ = build(TEXTURE_BODY, TEXTURE_ASSETS)
    assert mjm.ntex == 1
    start, count = int(mjm.tex_adr[0]), 8 * 8 * int(mjm.tex_nchannel[0])
    texels = np.asarray(mjm.tex_data[start:start + count]).reshape(8, 8, -1)[:, :, :3]
    np.testing.assert_allclose(image, srgb_to_linear(texels / 255), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(scene.texrepeat[:2], [[3, 2], [3, 2]])
    np.testing.assert_allclose(scene.texrepeat[2], [1, 1])
    np.testing.assert_array_equal(scene.texuniform, [True, True, False])
    off = host.scene(m, PathTrace(textures=False))
    np.testing.assert_array_equal(off.texture, -1)
    assert off.textures == ()


ROLE_ASSETS = '''
  <texture name="albedo" type="2d" builtin="checker" width="4" height="4" rgb1="1 .5 0" rgb2="0 0 1"/>
  <texture name="rough" type="2d" builtin="checker" width="4" height="4" rgb1=".2 .4 .6" rgb2="0 .1 0"/>
  <texture name="bump" type="2d" builtin="flat" width="4" height="4" rgb1=".5 .5 1"/>
  <texture name="glow" type="2d" builtin="checker" width="4" height="4" rgb1="1 1 1" rgb2=".5 .5 .5"/>
  <texture name="mask" type="2d" builtin="checker" width="4" height="4" rgb1="1 1 1" rgb2="0 0 0"/>
  <texture name="orm" type="2d" builtin="flat" width="4" height="4" rgb1="1 .25 .75"/>
  <texture name="cube" type="cube" builtin="flat" width="4" height="4" rgb1="1 1 1"/>
  <material name="pbr">
    <layer texture="albedo" role="rgb"/>
    <layer texture="rough" role="roughness"/>
    <layer texture="bump" role="normal"/>
    <layer texture="glow" role="emissive"/>
    <layer texture="mask" role="opacity"/>
    <layer texture="orm" role="orm"/>
  </material>
  <material name="packed">
    <layer texture="orm" role="orm"/>
  </material>
'''
ROLE_BODY = '''
  <geom name="floor" type="plane" size="1 1 .1" material="pbr"/>
  <geom name="ball" type="sphere" size=".1" pos="0 0 2" material="pbr"/>
  <geom name="metal" type="plane" size="1 1 .1" pos="0 0 1" material="packed"/>
  <geom name="plain" type="plane" size="1 1 .1" pos="0 0 3"/>
'''
SLOT_FIELDS = tuple('texture' if slot == 'base_color' else f'{slot}_texture' for slot in TEXTURE_SLOTS)


def model_texels(mjm, name):
    """The id and the uint8 texels (H, W, C) of a model texture."""
    texture = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_TEXTURE, name)
    height, width = int(mjm.tex_height[texture]), int(mjm.tex_width[texture])
    channels = int(mjm.tex_nchannel[texture])
    start = int(mjm.tex_adr[texture])
    return texture, np.asarray(mjm.tex_data[start:start + height * width * channels]).reshape(height, width, channels)


def slot_table(scene):
    """``{slot: (ngeom,) indices}`` of the six texture slots of a scene."""
    return {slot: getattr(scene, field) for slot, field in zip(TEXTURE_SLOTS, SLOT_FIELDS, strict=True)}


def test_texture_slots_from_model_roles():
    mjm, m = build(ROLE_BODY, ROLE_ASSETS)
    scene = host.scene(m)
    slots = slot_table(scene)
    for slot, field in zip(TEXTURE_SLOTS, SLOT_FIELDS, strict=True):
        value = getattr(scene, field)
        assert value.shape == (4,) and value.dtype == np.int32 and not value.flags.writeable
        assert value[1] == -1 and value[3] == -1, slot
    floor = {slot: int(index[0]) for slot, index in slots.items()}
    assert floor['base_color'] == 0 and floor['alpha'] == -1
    assert len({floor[slot] for slot in ('base_color', 'emission', 'roughness', 'metallic', 'normal')}) == 5
    assert slots['base_color'][2] == -1 and slots['normal'][2] == -1 and slots['emission'][2] == -1
    assert slots['roughness'][2] == slots['metallic'][2] == floor['metallic'] >= 0
    assert len(scene.textures) == 5
    assert all(image.dtype == np.float32 and image.shape == (4, 4, 3) and not image.flags.writeable
               for image in scene.textures)
    raw = {name: model_texels(mjm, name) for name in ('albedo', 'rough', 'bump', 'glow', 'orm')}
    expected = {
        'base_color': srgb_to_linear(raw['albedo'][1][..., :3] / 255),
        'emission': srgb_to_linear(raw['glow'][1][..., :3] / 255),
        'roughness': raw['rough'][1][..., :3] / 255,
        'metallic': raw['orm'][1][..., :3] / 255,
        'normal': raw['bump'][1][..., :3] / 255,
    }
    for slot, image in expected.items():
        np.testing.assert_allclose(scene.textures[floor[slot]], image, rtol=1e-6, atol=1e-7, err_msg=slot)
    for slot, name in (('base_color', 'albedo'), ('roughness', 'rough'), ('metallic', 'orm')):
        np.testing.assert_array_equal(scene.textures[floor[slot]], host.texture_image(m, raw[name][0], slot))


def test_alpha_slot_only_where_cut():
    mjm, m = build(ROLE_BODY, ROLE_ASSETS)
    scene = host.scene(m, PathTrace(materials={('geom', 'floor'): PathMaterial(alpha_cutoff=.5),
                                               ('geom', 'ball'): PathMaterial(alpha_cutoff=.5)}))
    np.testing.assert_array_equal(scene.cutout, [True, True, False, False])
    alpha = scene.alpha_texture
    assert alpha[0] >= 0 and alpha[1] == -1 and alpha[2] == -1
    mask = model_texels(mjm, 'mask')[1]
    np.testing.assert_allclose(scene.textures[alpha[0]], np.repeat(mask[..., :1] / 255, 3, axis=2), rtol=1e-6)
    assert len(scene.textures) == 6
    np.testing.assert_array_equal(scene.texture, host.scene(m).texture)


def test_texture_overrides():
    mjm, m = build(ROLE_BODY, ROLE_ASSETS)
    rgba = pixels((2, 3, 4))
    image = PathImage(rgba)
    gray = pixels((2, 2), np.float32)
    mask_id = model_texels(mjm, 'mask')[0]
    settings = PathTrace(materials={
        'pbr': PathMaterial(normal_texture=False, emission_texture='albedo'),
        ('geom', 'metal'): PathMaterial(base_color_texture=image, roughness_texture=PathImage(gray, srgb=False),
                                        metallic_texture=PathImage(gray, srgb=False), alpha_cutoff=.5),
        ('geom', 'plain'): PathMaterial(base_color_texture=PathImage(rgba.copy()), alpha_texture=mask_id,
                                        alpha_cutoff=.25),
        ('geom', 'ball'): PathMaterial(base_color_texture=image),
    })
    scene = host.scene(m, settings)
    slots = slot_table(scene)
    assert slots['normal'][0] == -1 and slots['emission'][0] == slots['base_color'][0] == 0
    assert all(slots[slot][1] == -1 for slot in TEXTURE_SLOTS)
    metal = {slot: int(index[2]) for slot, index in slots.items()}
    np.testing.assert_allclose(scene.textures[metal['base_color']], srgb_to_linear(rgba[..., :3] / 255), rtol=1e-6,
                               atol=1e-7)
    assert metal['roughness'] == metal['metallic'] >= 0
    np.testing.assert_allclose(scene.textures[metal['roughness']], np.repeat(gray[..., None], 3, axis=2), rtol=1e-6)
    np.testing.assert_allclose(scene.textures[metal['alpha']], np.repeat(rgba[..., 3:] / 255, 3, axis=2), rtol=1e-6)
    assert slots['base_color'][3] == metal['base_color']
    mask = model_texels(mjm, 'mask')[1]
    np.testing.assert_allclose(scene.textures[slots['alpha'][3]], np.repeat(mask[..., :1] / 255, 3, axis=2),
                               rtol=1e-6)
    assert slots['alpha'][3] != metal['alpha']
    assert len(scene.textures) == len({index for value in slots.values() for index in value.tolist() if index >= 0})


def test_alpha_from_four_channel_base_color():
    _, m = build(ROLE_BODY, ROLE_ASSETS)
    image = PathImage(pixels((3, 2, 4)))
    for fields, expect in (({'alpha_cutoff': .5}, True), ({}, False),
                           ({'alpha_cutoff': .5, 'alpha_texture': False}, False)):
        scene = host.scene(m, PathTrace(materials={('geom', 'plain'): PathMaterial(base_color_texture=image,
                                                                                   **fields)}))
        assert (scene.alpha_texture[3] >= 0) == expect, fields
    three = PathImage(pixels((3, 2, 3)))
    scene = host.scene(m, PathTrace(materials={('geom', 'plain'): PathMaterial(base_color_texture=three,
                                                                               alpha_cutoff=.5)}))
    assert scene.alpha_texture[3] == -1 and scene.cutout[3]


def test_texture_slots_off():
    _, m = build(ROLE_BODY, ROLE_ASSETS)
    settings = PathTrace(textures=False, materials={('geom', 'plain'): PathMaterial(base_color_texture=PathImage(
        pixels()), alpha_cutoff=.5)})
    scene = host.scene(m, settings)
    for value in slot_table(scene).values():
        np.testing.assert_array_equal(value, -1)
    assert scene.textures == () and scene.cutout[3]


def test_one_column_texture_table():
    _, m = build(ROLE_BODY, ROLE_ASSETS)
    single = dataclasses.replace(m, arrays={**m.arrays, 'mat_texid': np.asarray(m.mat_texid)[:, 1].copy()})
    scene = host.scene(single)
    np.testing.assert_array_equal(scene.texture, [0, -1, -1, -1])
    assert len(scene.textures) == 1
    for slot, value in slot_table(scene).items():
        if slot != 'base_color':
            np.testing.assert_array_equal(value, -1)


@pytest.mark.parametrize('material,match', [
    (PathMaterial(base_color_texture='nope'), 'names no texture'),
    (PathMaterial(emission_texture=99), 'out of range'),
    (PathMaterial(normal_texture='cube'), '2-D'),
    (PathMaterial.cutout('missing'), 'names no texture'),
])
@pytest.mark.parametrize('textures', [True, False])
def test_texture_override_refusals(material, match, textures):
    _, m = build(ROLE_BODY, ROLE_ASSETS)
    with pytest.raises(ValueError, match=match):
        host.scene(m, PathTrace(textures=textures, materials={('geom', 'plain'): material}))


def test_texture_image():
    mjm, m = build(ROLE_BODY, ROLE_ASSETS)
    albedo, texels = model_texels(mjm, 'albedo')
    color = host.texture_image(m, albedo, 'base_color')
    assert color.shape == (4, 4, 3) and color.dtype == np.float32
    np.testing.assert_allclose(color, srgb_to_linear(texels[..., :3] / 255), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(host.texture_image(m, np.int64(albedo), 'emission'), color)
    for slot in ('roughness', 'metallic', 'normal'):
        np.testing.assert_allclose(host.texture_image(m, albedo, slot), texels[..., :3] / 255, rtol=1e-6)
    np.testing.assert_allclose(host.texture_image(m, albedo, 'alpha'), np.repeat(texels[..., :1] / 255, 3, axis=2),
                               rtol=1e-6)
    rgba = pixels((2, 3, 4))
    image = PathImage(rgba)
    np.testing.assert_allclose(host.texture_image(m, image, 'base_color'), srgb_to_linear(rgba[..., :3] / 255),
                               rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(host.texture_image(m, image, 'normal'), rgba[..., :3] / 255, rtol=1e-6)
    np.testing.assert_allclose(host.texture_image(m, image, 'alpha'), np.repeat(rgba[..., :1] / 255, 3, axis=2),
                               rtol=1e-6)
    np.testing.assert_allclose(host.texture_image(m, PathImage(rgba, srgb=False), 'base_color'), rgba[..., :3] / 255,
                               rtol=1e-6)
    gray = pixels((2, 2), np.float32)
    np.testing.assert_allclose(host.texture_image(m, PathImage(gray, srgb=False), 'emission'),
                               np.repeat(gray[..., None], 3, axis=2), rtol=1e-6)
    np.testing.assert_allclose(host.texture_image(m, PathImage(gray), 'base_color'),
                               np.repeat(srgb_to_linear(np.clip(gray, 0, 1))[..., None], 3, axis=2), rtol=1e-6,
                               atol=1e-7)


@pytest.mark.parametrize('texture,slot,error', [
    (0, 'albedo', ValueError), (-1, 'base_color', ValueError), (7, 'base_color', ValueError),
    (6, 'base_color', ValueError), ('albedo', 'base_color', TypeError), (True, 'base_color', TypeError),
    (1.5, 'base_color', TypeError), (np.zeros((2, 2, 3)), 'base_color', TypeError),
])
def test_texture_image_rejects(texture, slot, error):
    _, m = build(ROLE_BODY, ROLE_ASSETS)
    with pytest.raises(error, match='pathtrace'):
        host.texture_image(m, texture, slot)


# Names and the demo


def test_geom_name():
    _, m = build('<geom name="ball" type="sphere" size=".1"/><geom type="box" size=".1 .1 .1"/>')
    assert host.geom_name(m, 0) == 'ball' and host.geom_name(m, 1) == 'geom[1]'
    with pytest.raises(IndexError):
        host.geom_name(m, 2)


def test_demo_room():
    if not DEMO.exists():
        pytest.skip(f'{DEMO} is missing')
    mjm = mujoco.MjModel.from_xml_path(str(DEMO))
    m = loader.put_model(mjm)
    settings = PathTrace(materials={'light': PathMaterial.emitter((12, 12, 10)), 'glass': PathMaterial.glass(1.5),
                                    'metal': PathMaterial.metal((.9, .8, .6), .25)})
    scene = host.scene(m, settings)
    panel = mjm.geom('light_panel').id
    assert scene.lights.geom_light[panel] >= 0 and scene.lights.kind[scene.lights.geom_light[panel]] == BOX
    np.testing.assert_allclose(scene.emission[panel], [12, 12, 10])
    assert np.count_nonzero(scene.lights.kind <= POINT) == int(np.count_nonzero(mjm.light_active))
    glass = mjm.geom('glass_sphere').id
    assert scene.material[glass, MATERIAL.index('transmission')] == 1
    floor = mjm.geom('floor').id
    assert scene.texture[floor] == 0 and len(scene.textures) == 1
    octahedron = mjm.geom('octahedron').id
    assert scene.mesh_geoms.tolist() == [octahedron] and scene.instance_start.tolist() == [0, 1]
    assert np.count_nonzero(scene.tile_face >= 0) == mjm.mesh_facenum[mjm.geom_dataid[octahedron]]
    position, axes = host.light_frames(scene, np.zeros((1, mjm.ngeom, 3)), np.zeros((1, mjm.ngeom, 3, 3)),
                                       np.zeros((1, mjm.nlight, 3)), np.tile([0., 0., -1.], (1, mjm.nlight, 1)))
    assert position.shape == (1, len(scene.lights.kind), 3) and axes.shape == (1, len(scene.lights.kind), 3, 3)
