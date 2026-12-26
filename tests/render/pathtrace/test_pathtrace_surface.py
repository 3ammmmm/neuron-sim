"""The surface stage of the path tracer: texture coordinates, per-geom material, emission and light gathers, the
material overrides, the base colour, emission, roughness and metallic textures, normal maps (with the texture
handedness of mirrored faces), alpha and cutouts, argument checks, and the kernels against the reference in the
NKI simulator (including geoms in several one-hot chunks and finite outputs for all-zero lanes).

Scenes are tiny inline models with builtin textures; exact texel values come from ``PathImage`` overrides.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_scene import host
from neuron_sim.render.pathtrace.pathtrace_scene.static import PathImage, PathMaterial, PathTrace
from neuron_sim.render.pathtrace.pathtrace_surface import reference as sr
from neuron_sim.render.pathtrace.pathtrace_surface.static import BINDING, CUTOUT, Surface
from neuron_sim.runtime import loader

UP = (0., 0., 1.)
X_AXIS = (1., 0., 0.)
ZERO = (0., 0., 0.)
ASSETS = Path(__file__).resolve().parents[3] / 'examples' / 'assets'

XML = '''<mujoco>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".9 .8 .7" rgb2=".1 .2 .3" width="4" height="4"/>
    <material name="tiles" texture="grid"/>
    <material name="scaled" texture="grid" texrepeat="2 3" texuniform="true"/>
    <material name="glow" emission="2" rgba="1 .5 .25 1"/>
  </asset>
  <worldbody>
    <camera name="eye" pos="0 -6 1" xyaxes="1 0 0 0 0 1" resolution="8 6"/>
    <geom name="floor" type="plane" size="2 1 .1" material="tiles"/>
    <geom name="ground" type="plane" size="0 0 .1" pos="0 0 -1" material="tiles"/>
    <geom name="patch" type="plane" size="1 1 .1" pos="0 0 -2" material="scaled"/>
    <geom name="ball" type="sphere" size=".25" pos="0 0 2" material="glow"/>
    <geom name="block" type="box" size=".1 .2 .3" pos="-1 0 2" rgba=".2 .4 .6 .5"/>
    <geom name="hidden" type="sphere" size=".1" pos="1 1 1" group="4"/>
  </worldbody>
</mujoco>'''


def setup(settings=None, dtype=np.float64, xml=XML):
    """``(mjm, scene)`` of ``xml`` with the model cast to ``dtype``."""
    mjm = mujoco.MjModel.from_xml_string(xml)
    return mjm, host.scene(loader.put_model(mjm).cast(dtype), settings)


def geom(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def materials(**overrides):
    """``PathTrace`` with per-geom material overrides given as ``name=PathMaterial(...)``."""
    return PathTrace(materials={('geom', name): material for name, material in overrides.items()})


def image(rgb, columns=1):
    """A float ``PathImage`` of one row of texels with raw (linear) values."""
    pixels = np.asarray(rgb, np.float32).reshape(1, columns, 3)
    return PathImage(pixels, srgb=False)


def lanes(mjm, *hits, dtype=np.float64):
    """Arguments of ``surface`` for one environment, one lane per hit.

    A hit is a dict with ``geom`` (a geom name or -1) and optionally ``uv``, ``normal``, ``shading`` (default the
    normal), ``tangent`` (three components), ``w`` (the texture handedness, default +1), ``wo`` and ``valid``.
    The ``tangent`` argument has width 4: the tangent, then ``w``.
    """
    rows = []
    for item in hits:
        normal = item.get('normal', UP)
        rows.append((item['geom'] if isinstance(item['geom'], int) else geom(mjm, item['geom']),
                     item.get('uv', (0., 0.)), normal, item.get('shading', normal),
                     (*item.get('tangent', ZERO), item.get('w', 1.)), item.get('wo', UP), item.get('valid', True)))
    geomid, uv, normal, shading, tangent, wo, valid = zip(*rows, strict=True)

    def floats(values, width):
        return np.asarray(values, dtype).reshape(1, len(hits), width)

    return {'geomid': np.asarray(geomid, np.int32).reshape(1, -1), 'uv': floats(uv, 2), 'normal': floats(normal, 3),
            'shading': floats(shading, 3), 'tangent': floats(tangent, 4), 'wo': floats(wo, 3),
            'valid': np.asarray(valid, bool).reshape(1, -1)}


def run_surface(scene, args, module=sr):
    return module.surface(scene, args['geomid'], args['uv'], args['normal'], args['shading'], args['tangent'],
                          args['wo'], args['valid'])


def texel_centre(row, col, height=4, width=4, size=(2., 1.)):
    """Raw plane coordinates of a texel centre of a stretched plane of half sizes ``size`` (texrepeat 1)."""
    u, v = (col + .5) / width, (row + .5) / height
    return 2 * size[0] * u - size[0], size[1] - 2 * size[1] * v


# Bindings


def test_bindings():
    assert BINDING.reads == ('geomid', 'uv', 'normal', 'shading', 'tangent', 'wo')
    assert BINDING.writes == ('material', 'emitted', 'light', 'shading_out', 'albedo')
    assert CUTOUT.reads == ('geomid', 'uv') and CUTOUT.writes == ('cut',)
    assert Surface._fields == ('material', 'emitted', 'light', 'shading', 'albedo')


# Texture coordinates


def test_texture_coordinates_stretched_plane():
    """A finite plane maps its extent to [0, 1] with v flipped: the top left corner is (0, 0)."""
    mjm, scene = setup()
    floor = geom(mjm, 'floor')
    uv = np.array([[-1.5, .5], [1.5, -.5], [0., 0.], [-1., .5]])
    coords = sr.texture_coordinates(scene, np.full(4, floor), uv)
    np.testing.assert_allclose(coords, [[.125, .25], [.875, .75], [.5, .5], [.25, .25]], atol=1e-12)


def test_texture_coordinates_infinite_plane_wraps():
    """An infinite plane repeats per unit length; coordinates wrap and v flips."""
    mjm, scene = setup()
    ground = geom(mjm, 'ground')
    uv = np.array([[2.25, -.75], [-0.25, 3.5]])
    coords = sr.texture_coordinates(scene, np.full(2, ground), uv)
    np.testing.assert_allclose(coords, [[.25, .75], [.75, .5]], atol=1e-12)


def test_texture_coordinates_uniform_repeat():
    """``texuniform`` repeats per unit length scaled by ``texrepeat``, even on a finite plane."""
    mjm, scene = setup()
    patch = geom(mjm, 'patch')
    coords = sr.texture_coordinates(scene, np.array([patch]), np.array([[.3, .1]]))
    np.testing.assert_allclose(coords, [[.6, 1 - .3]], atol=1e-12)


def test_texture_coordinates_other_geoms_and_misses():
    """Other geoms use ``uv * texrepeat`` wrapped; a geom id of -1 gives 0."""
    mjm, scene = setup()
    ball = geom(mjm, 'ball')
    coords = sr.texture_coordinates(scene, np.array([ball, -1]), np.array([[1.25, .25], [.5, .5]]))
    np.testing.assert_allclose(coords, [[.25, .75], [0., 0.]], atol=1e-12)


def test_texture_coordinates_checks():
    mjm, scene = setup()
    with pytest.raises(TypeError):
        sr.texture_coordinates(scene, np.zeros(2), np.zeros((2, 2)))
    with pytest.raises(TypeError):
        sr.texture_coordinates(scene, np.zeros(2, np.int32), np.zeros((2, 2), np.int32))
    with pytest.raises(ValueError):
        sr.texture_coordinates(scene, np.zeros(2, np.int32), np.zeros((3, 2)))


# Gathers


def test_material_emission_and_light_gathers():
    """Found lanes read their geom's rows; misses, hidden geoms and invalid lanes are zero with light -1."""
    mjm, scene = setup()
    args = lanes(mjm, {'geom': 'ball', 'normal': (0., 1., 0.)}, {'geom': 'block', 'normal': (-1., 0., 0.)},
                 {'geom': -1, 'normal': ZERO}, {'geom': 'hidden'}, {'geom': 'ball', 'valid': False})
    result = run_surface(scene, args)
    ball, block = geom(mjm, 'ball'), geom(mjm, 'block')
    material, emission = np.asarray(scene.material), np.asarray(scene.emission)
    geom_light = np.asarray(scene.lights.geom_light)
    assert result.material.shape == (1, 5, 9) and result.light.dtype == np.int32
    np.testing.assert_array_equal(result.material[0, :2], material[[ball, block]])
    np.testing.assert_array_equal(result.emitted[0, :2], emission[[ball, block]])
    np.testing.assert_array_equal(result.light[0], [geom_light[ball], geom_light[block], -1, -1, -1])
    np.testing.assert_array_equal(result.shading[0, :2], [[0., 1., 0.], [-1., 0., 0.]])
    np.testing.assert_array_equal(result.albedo[0, :2], material[[ball, block], :3])
    assert geom_light[ball] >= 0 and emission[ball].max() > 0
    for name in ('material', 'emitted', 'shading', 'albedo'):
        np.testing.assert_array_equal(getattr(result, name)[0, 2:], 0.)


def test_material_overrides():
    """Overridden columns reach the surface: base colour, metallic, roughness and rough transmission."""
    settings = materials(block=PathMaterial(base_color=(.1, .2, .3), metallic=.4, roughness=.7,
                                            transmission=1., transmission_roughness=.25))
    mjm, scene = setup(settings)
    result = run_surface(scene, lanes(mjm, {'geom': 'block'}))
    red, green, blue, metallic, roughness, _, transmission, _, rough_glass = result.material[0, 0]
    np.testing.assert_allclose((red, green, blue, metallic, roughness, transmission, rough_glass),
                               (.1, .2, .3, .4, .7, 1., .25))
    np.testing.assert_allclose(result.albedo[0, 0], (.1, .2, .3))


def test_untextured_scene_passes_rows_through():
    """Without textures the material, emission and shading normal are the scene's rows and the input, unchanged."""
    mjm, scene = setup(PathTrace(textures=False))
    assert not scene.textures
    shading = np.array([.6, 0., .8])
    result = run_surface(scene, lanes(mjm, {'geom': 'floor', 'uv': (.3, .2), 'shading': tuple(shading)}))
    floor = geom(mjm, 'floor')
    np.testing.assert_array_equal(result.material[0, 0], np.asarray(scene.material)[floor])
    np.testing.assert_array_equal(result.shading[0, 0], shading)


# Textures


def test_base_colour_texture():
    """The base colour texture multiplies the base colour at the nearest texel; the albedo is the product."""
    mjm, scene = setup()
    floor = geom(mjm, 'floor')
    texture = scene.textures[int(scene.texture[floor])]
    assert texture.shape == (4, 4, 3)
    cells = [(0, 0), (0, 1), (1, 0), (3, 3), (2, 1)]
    result = run_surface(scene, lanes(mjm, *({'geom': 'floor', 'uv': texel_centre(*cell)} for cell in cells)))
    base = np.asarray(scene.material)[floor, :3]
    expected = np.stack([base * texture[row, col] for row, col in cells])
    np.testing.assert_allclose(result.albedo[0], expected, rtol=1e-6)
    np.testing.assert_allclose(result.material[0, :, :3], expected, rtol=1e-6)
    assert not np.allclose(expected[0], expected[4])


def test_emission_texture():
    """The emission texture multiplies the emitted radiance."""
    settings = materials(floor=PathMaterial(emission=(1., 2., 4.), emission_texture=image((.5, .25, 1.))))
    mjm, scene = setup(settings)
    result = run_surface(scene, lanes(mjm, {'geom': 'floor', 'uv': (.5, .5)}))
    np.testing.assert_allclose(result.emitted[0, 0], (.5, .5, 4.), rtol=1e-6)
    # a textured emitter is not a sampled light, so the hit carries no light index
    assert scene.lights.geom_light[geom(mjm, 'floor')] == -1 and result.light[0, 0] == -1


def test_roughness_and_metallic_channels():
    """Roughness reads the green channel, metallic the blue channel of one metallic-roughness image."""
    packed = image((.1, .5, .25))
    settings = materials(floor=PathMaterial(roughness=.8, metallic=.6, roughness_texture=packed,
                                            metallic_texture=packed))
    mjm, scene = setup(settings)
    result = run_surface(scene, lanes(mjm, {'geom': 'floor', 'uv': (.1, -.2)}))
    metallic, roughness = result.material[0, 0, 3], result.material[0, 0, 4]
    np.testing.assert_allclose((metallic, roughness), (.6 * .25, .8 * .5), rtol=1e-6)


# Normal maps


def normal_mapped(rgb, scale=None, **hit):
    """Surface of one floor hit with a one-texel normal map of ``rgb``."""
    mjm, scene = setup(materials(floor=PathMaterial(normal_texture=image(rgb), normal_scale=scale)))
    return run_surface(scene, lanes(mjm, {'geom': 'floor', 'uv': (.2, .3), 'tangent': X_AXIS, **hit}))


def test_flat_normal_map_keeps_normal():
    result = normal_mapped((.5, .5, 1.))
    np.testing.assert_allclose(result.shading[0, 0], UP, atol=1e-12)


def test_tilted_normal_map_rotates_normal():
    """``2 rgb - 1 = (1, 0, 1)`` tilts the normal 45 degrees toward the tangent; the scale shortens the tilt."""
    np.testing.assert_allclose(normal_mapped((1., .5, 1.)).shading[0, 0], np.array([1., 0., 1.]) / np.sqrt(2),
                               atol=1e-12)
    scaled = np.array([.5, 0., 1.]) / np.sqrt(1.25)
    np.testing.assert_allclose(normal_mapped((1., .5, 1.), scale=.5).shading[0, 0], scaled, atol=1e-12)
    bitangent = np.array([0., 1., 1.]) / np.sqrt(2)
    np.testing.assert_allclose(normal_mapped((.5, 1., 1.)).shading[0, 0], bitangent, atol=1e-12)


def test_normal_map_keeps_normal_without_tangent_or_when_it_flips():
    """No tangent, a mapped normal below the surface, or one that hides ``wo`` keeps the shading normal."""
    np.testing.assert_allclose(normal_mapped((1., .5, 1.), tangent=ZERO).shading[0, 0], UP)
    np.testing.assert_allclose(normal_mapped((1., .5, 0.)).shading[0, 0], UP)
    grazing = tuple(np.array([-1., 0., .2]) / np.sqrt(1.04))
    np.testing.assert_allclose(normal_mapped((1., .5, 1.), wo=grazing).shading[0, 0], UP)


def mirror(vector):
    """The mirror image about the plane of the tangent (x) and the normal (z) of the floor hits: y negated."""
    return np.asarray(vector) * np.array([1., -1., 1.])


@pytest.mark.parametrize('rgb', [(.5, 1., 1.), (.7, .9, .8), (.2, .15, .9)])
def test_mirrored_texture_coordinates_tilt_the_mapped_normal_the_other_way(rgb):
    """``w = -1`` gives the mirror image of the ``w = +1`` normal about the ``T, N`` plane: the bitangent is
    ``w (N x T)``, so the green channel tilts the normal toward increasing v on a mirrored face too."""
    right = normal_mapped(rgb).shading[0, 0]
    mirrored = normal_mapped(rgb, w=-1.).shading[0, 0]
    assert abs(right[1]) > .1
    np.testing.assert_allclose(mirrored, mirror(right), atol=1e-12)
    np.testing.assert_allclose(normal_mapped((.5, 1., 1.), w=-1.).shading[0, 0], np.array([0., -1., 1.]) / np.sqrt(2),
                               atol=1e-12)
    # Without a y component the handedness changes nothing.
    flat = normal_mapped((1., .5, 1.)).shading[0, 0]
    np.testing.assert_allclose(normal_mapped((1., .5, 1.), w=-1.).shading[0, 0], flat, atol=0)


def test_width_three_tangent_reads_as_right_handed():
    """A tangent without the handedness column gives exactly the ``w = +1`` surface."""
    mjm, scene = setup(TEXTURED)
    hits = [{'geom': 'floor', 'uv': uv, 'tangent': X_AXIS, 'wo': (0., .1, .995)}
            for uv in ((.2, .3), (-1.5, .7), (1.1, -.4))]
    args = lanes(mjm, *hits)
    narrow = run_surface(scene, {**args, 'tangent': args['tangent'][..., :3]})
    wide = run_surface(scene, args)
    for name in Surface._fields:
        np.testing.assert_array_equal(getattr(narrow, name), getattr(wide, name), err_msg=name)


def test_handedness_does_not_change_surfaces_without_normal_maps():
    """Without a normal texture the sign of ``w`` changes nothing."""
    mjm, scene = setup()
    hits = [{'geom': name, 'uv': (.3, -.2), 'tangent': X_AXIS} for name in ('floor', 'ground', 'patch', 'ball')]
    right = run_surface(scene, lanes(mjm, *hits))
    mirrored = run_surface(scene, lanes(mjm, *({**hit, 'w': -1.} for hit in hits)))
    for name in Surface._fields:
        np.testing.assert_array_equal(getattr(mirrored, name), getattr(right, name), err_msg=name)


def test_shading_turned_to_geometric_side():
    mjm, scene = setup(PathTrace(textures=False))
    result = run_surface(scene, lanes(mjm, {'geom': 'block', 'normal': UP, 'shading': (0., .6, -.8)}))
    np.testing.assert_allclose(result.shading[0, 0], (0., -.6, .8))


# Alpha and cutouts


def test_alpha_and_cutout_mask():
    """The alpha texture's red channel multiplies alpha; hits below the cutoff are cut, others and misses not."""
    settings = materials(floor=PathMaterial.cutout(image((.2, .2, .2, .9, .9, .9), columns=2), cutoff=.5),
                         ball=PathMaterial(alpha=.3, alpha_cutoff=.5))
    mjm, scene = setup(settings)
    args = lanes(mjm, {'geom': 'floor', 'uv': (-1., 0.)}, {'geom': 'floor', 'uv': (1., 0.)}, {'geom': 'ball'},
                 {'geom': 'block'}, {'geom': -1}, {'geom': 'floor', 'uv': (-1., 0.), 'valid': False})
    value = sr.alpha(scene, args['geomid'], args['uv'], args['valid'])
    np.testing.assert_allclose(value[0], [.2, .9, .3, .5, 0., 0.], rtol=1e-6)
    cut = sr.cutout(scene, args['geomid'], args['uv'], args['valid'])
    assert cut.dtype == np.bool_
    np.testing.assert_array_equal(cut[0], [True, False, True, False, False, False])


def test_no_cutout_without_cutoff():
    mjm, scene = setup()
    args = lanes(mjm, {'geom': 'block'}, {'geom': 'floor', 'uv': (.4, .4)})
    assert not sr.cutout(scene, args['geomid'], args['uv'], args['valid']).any()


# Argument checks and dtypes


def test_argument_checks():
    mjm, scene = setup()
    args = lanes(mjm, {'geom': 'ball'})
    with pytest.raises(TypeError):
        run_surface(scene, {**args, 'geomid': args['geomid'].astype(np.float64)})
    with pytest.raises(TypeError):
        run_surface(scene, {**args, 'valid': args['valid'].astype(np.int32)})
    with pytest.raises(TypeError):
        run_surface(scene, {**args, 'wo': args['wo'].astype(np.int64)})
    with pytest.raises(ValueError):
        run_surface(scene, {**args, 'normal': args['normal'][..., :2]})
    with pytest.raises(ValueError, match='tangent'):
        run_surface(scene, {**args, 'tangent': np.zeros((1, 1, 5))})
    with pytest.raises(TypeError, match='tangent'):
        run_surface(scene, {**args, 'tangent': args['tangent'].astype(np.int64)})
    with pytest.raises(ValueError):
        sr.cutout(scene, args['geomid'], args['uv'], np.ones((1, 2), bool))


def test_float32_stays_float32():
    mjm, scene = setup(dtype=np.float32)
    result = run_surface(scene, lanes(mjm, {'geom': 'floor', 'uv': (.1, .1)}, dtype=np.float32))
    for name in ('material', 'emitted', 'shading', 'albedo'):
        assert getattr(result, name).dtype == np.float32
    args = lanes(mjm, {'geom': 'floor'}, dtype=np.float32)
    assert sr.alpha(scene, args['geomid'], args['uv'], args['valid']).dtype == np.float32


# Kernels against the reference (NKI simulator)

TEXTURED = materials(
    floor=PathMaterial(emission=(.5, .5, .5), emission_texture=image((1., .5, .25, .25, .5, 1.), columns=2),
                       roughness_texture=image((0., .5, 0.)), metallic=.5, metallic_texture=image((0., 0., .5)),
                       normal_texture=image((.7, .4, .9, .3, .6, .95), columns=2), normal_scale=.8),
    ball=PathMaterial(alpha=.3, alpha_cutoff=.5),
    patch=PathMaterial.cutout(image((.2, .2, .2, .9, .9, .9), columns=2), cutoff=.5),
)


def random_lanes(mjm, seed, count=300):
    """Random float32 lanes over every geom kind, misses, hidden geoms and invalid lanes; plane hits get a random
    texture handedness (drawn from their own generator, so the other draws stay as they were)."""
    rng = np.random.default_rng(seed)
    signs = np.random.default_rng(seed + 1000)
    names = ['floor', 'ground', 'patch', 'ball', 'block', 'hidden', -1]
    hits = []
    for _ in range(count):
        name = names[rng.integers(len(names))]
        hit = {'geom': name, 'valid': bool(rng.random() < .9)}
        if name in ('floor', 'ground', 'patch'):
            hit['uv'] = tuple(rng.uniform((-2., -1.), (2., 1.)))
            hit['tangent'] = X_AXIS
            hit['w'] = float(signs.choice((-1., 1.)))
            wo = np.array([*rng.uniform(-.3, .3, 2), 1.])
            hit['wo'] = tuple(wo / np.linalg.norm(wo))
        else:
            normal = rng.normal(size=3)
            normal /= np.linalg.norm(normal)
            hit['normal'] = tuple(normal)
            hit['wo'] = tuple(normal)
            hit['uv'] = tuple(rng.uniform(0., 1., 2))
        hits.append(hit)
    hits.append({'geom': 'floor', 'uv': (.3, .4), 'tangent': X_AXIS, 'wo': (-.98, 0., .2)})
    return lanes(mjm, *hits, dtype=np.float32)


def assert_surfaces_close(got, expected):
    np.testing.assert_array_equal(got.light, expected.light)
    for name in ('material', 'emitted', 'albedo'):
        np.testing.assert_allclose(getattr(got, name), getattr(expected, name), rtol=1e-5, atol=1e-6, err_msg=name)
    np.testing.assert_allclose(got.shading, expected.shading, rtol=1e-4, atol=1e-5)


@pytest.mark.simulator
def test_kernel_surface_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk

    mjm, scene = setup(TEXTURED, dtype=np.float32)
    args = random_lanes(mjm, 3)
    got = run_surface(scene, args, sk)
    expected = run_surface(scene, args)
    assert got.material.dtype == np.float32 and got.light.dtype == np.int32
    assert_surfaces_close(got, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('w', [1., -1.])
def test_kernel_normal_map_handedness_matches_reference(w):
    """The kernel applies the texture handedness as the reference does, for ``w = +1`` and ``w = -1``, and pads a
    width-3 tangent with ``w = +1``."""
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk

    mjm, scene = setup(TEXTURED, dtype=np.float32)
    hits = [{'geom': 'floor', 'uv': uv, 'tangent': X_AXIS, 'w': w, 'wo': (0., .1, .995)}
            for uv in ((.2, .3), (-1.5, .7), (1.1, -.4), (-.3, -.8))]
    args = lanes(mjm, *hits, dtype=np.float32)
    got = run_surface(scene, args, sk)
    expected = run_surface(scene, args)
    assert_surfaces_close(got, expected)
    other = run_surface(scene, lanes(mjm, *({**hit, 'w': -w} for hit in hits), dtype=np.float32))
    assert np.abs(other.shading - expected.shading).max() > 1e-3
    if w > 0:
        narrow = run_surface(scene, {**args, 'tangent': args['tangent'][..., :3]}, sk)
        assert_surfaces_close(narrow, expected)


@pytest.mark.simulator
def test_kernel_cutout_matches_reference():
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk

    mjm, scene = setup(TEXTURED, dtype=np.float32)
    args = random_lanes(mjm, 4)
    got = sk.cutout(scene, args['geomid'], args['uv'], args['valid'])
    expected = sr.cutout(scene, args['geomid'], args['uv'], args['valid'])
    assert got.dtype == np.bool_ and expected.any() and not expected.all()
    np.testing.assert_array_equal(got, expected)


@pytest.mark.simulator
def test_kernel_gathers_across_chunks():
    """More than 64 visible geoms: the one-hot runs over several chunks and every geom gathers its own row."""
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk

    spheres = ''.join(f'<geom name="s{index}" type="sphere" size=".05" pos="{.2 * index} 0 1" '
                      f'rgba="{(index % 7) / 7:.3f} {(index % 5) / 5:.3f} .5 1"/>' for index in range(150))
    xml = (f'<mujoco><worldbody><camera name="eye" pos="0 -6 1" xyaxes="1 0 0 0 0 1" resolution="8 6"/>'
           f'{spheres}</worldbody></mujoco>')
    mjm, scene = setup(materials(s70=PathMaterial(emission=(1., 2., 3.)), s140=PathMaterial(roughness=.1)),
                       dtype=np.float32, xml=xml)
    names = [f's{index}' for index in (0, 63, 64, 70, 127, 128, 140, 149)]
    args = lanes(mjm, *({'geom': name, 'normal': (0., -1., 0.)} for name in names), {'geom': -1}, dtype=np.float32)
    got = run_surface(scene, args, sk)
    expected = run_surface(scene, args)
    assert_surfaces_close(got, expected)
    np.testing.assert_array_equal(got.material[0, :-1], np.asarray(scene.material)[[geom(mjm, n) for n in names]])


@pytest.mark.simulator
def test_kernel_outputs_finite_on_zero_lanes():
    """Lanes whose inputs are all zero (as in the resident loop) give finite outputs."""
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk

    _, scene = setup(TEXTURED, dtype=np.float32)
    for kernel in (sk.build(scene), sk.build_cutout(scene)):
        outputs = kernel.simulate_batch(*(np.zeros(shape, np.float32) for shape in kernel.shapes))
        outputs = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        assert len(outputs) == len(kernel.output_names)
        for output in outputs:
            assert np.isfinite(np.asarray(output)).all()


@pytest.mark.simulator
def test_kernel_rejects_float64_and_large_textures():
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk
    from neuron_sim.runtime import conv

    mjm, scene = setup(dtype=np.float32)
    with pytest.raises(TypeError):
        run_surface(scene, lanes(mjm, {'geom': 'ball'}), sk)
    packed = sk.textures(scene)
    assert packed.shape == (1, sum(texture.size for texture in scene.textures)) and packed.dtype == np.float32
    large = PathImage(np.ones((160, 160, 3), np.float32), srgb=False)
    _, scene = setup(materials(floor=PathMaterial(base_color_texture=large)), dtype=np.float32)
    with pytest.raises(conv.CapacityError, match='bytes'):
        sk.textures(scene)
    medium = PathImage(np.ones((64, 64, 3), np.float32), srgb=False)
    _, scene = setup(materials(floor=PathMaterial(base_color_texture=medium)), dtype=np.float32)
    with pytest.raises(conv.CapacityError, match='textures'):
        sk.build(scene, G=8)


@pytest.mark.simulator
@pytest.mark.parametrize('asset, overrides', [
    ('pathtrace_room.xml', {}),
    ('pathtrace_materials.xml', {'wall': PathMaterial(normal_texture='bumps', roughness=.6),
                                 'screen': PathMaterial.cutout('holes', .5)}),
])
def test_kernel_fits_the_demo_scenes(asset, overrides):
    """The demo scenes, with the textures the demo sets, fit the surface and cutout kernels with room left."""
    from neuron_sim.render.pathtrace.pathtrace_surface import kernel as sk
    from neuron_sim.runtime import conv

    path = ASSETS / asset
    if not path.exists():
        pytest.skip(f'{path} is missing')
    mjm = mujoco.MjModel.from_xml_path(str(path))
    scene = host.scene(loader.put_model(mjm).cast(np.float32), PathTrace(materials=overrides))
    assert len(scene.textures) == 1 + 2 * bool(overrides)
    packed = sk.textures(scene)
    assert 4 * packed.shape[1] * 4 <= conv.CAPACITY
    for build in (sk.build, sk.build_cutout):
        assert build(scene, G=1).G == 1
