"""Closed-form irradiance checks on frames produced by camlight and raster, then the kernel against the reference.

The kernel cases exercise the same lighting graph with changing frames on both CPU-based levels.
"""

import subprocess
from dataclasses import fields, replace
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.render.lighting.render_light_step.static import BINDING
from neuron_sim.render.lighting.render_light_step import reference as numpy_ref
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.chip_probe import resources

CAMERA = '<camera pos="0 0 1" resolution="1 1"/>'
PLANE = '<geom type="plane" size="0 0 .1" rgba=".25 .5 1 1"/>'
SUN = '<light type="directional" dir="0 0 -1" diffuse="1 .5 .25" specular="0 0 0"/>'
COLOR = np.array([.25, .5, 1.])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def step():
    from neuron_sim.render.lighting.render_light_step import reference as render_light_step
    return render_light_step


def frame(dtype, lights='', cameras=CAMERA, geoms=PLANE, asset='', states=(0,)):
    from neuron_sim.rigid.core.camlight import reference as camlight
    from neuron_sim.render.core.raster import reference as raster

    xml = f'<mujoco>{asset}<worldbody>{cameras}{geoms}{lights}</worldbody></mujoco>'
    source = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(source)
    batch = []
    for state in states:
        data = mujoco.MjData(source)
        data.qpos[:] = state
        mujoco.mj_forward(source, data)
        batch.append(data)
    data = loader.put_data(source, batch, model, dtype)
    posed = camlight.run(model.cast(dtype), data)
    return model, raster.run(model, posed)


def check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    np.testing.assert_array_equal(actual[expected == 0], 0)
    if dtype == np.float32:
        ratio = np.abs(actual - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(np.float32).eps)
        assert ratio.max(initial=0) <= 1
    else:
        testing.assert_fields({'raster_rgb': actual}, {'raster_rgb': expected}, 'raster', dtype=dtype)


def test_binding_and_directional(step, dtype):
    from neuron_sim.render.lighting.render_light_step import static

    model, data = frame(dtype, SUN)
    assert step.BINDING is static.BINDING
    assert step.BINDING.segment == 'render_light_step'
    assert set(step.BINDING.reads) == {'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir',
                                       'raster_depth', 'raster_geomid', 'raster_normal'}
    assert step.BINDING.writes == ('raster_rgb',)
    assert set(static.MODEL_FIELDS) <= model.arrays.keys()
    table = static.materials(model)
    assert table is static.materials(model) and all(not array.flags.writeable for array in table)
    data.raster_rgb.fill(np.nan)
    snapshot = {name: getattr(data, name).copy() for name in step.BINDING.reads}
    result = step.run(model, data)
    assert np.isnan(data.raster_rgb).all()
    for field in fields(data):
        if field.name != 'raster_rgb':
            assert getattr(result, field.name) is getattr(data, field.name)
    for name, before in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), before)
    np.testing.assert_array_equal(result.raster_rgb, np.full((1, 1, 1, 1, 3), .25, dtype), strict=True)


@pytest.mark.parametrize('count', [7, 129])
def test_moving_point_two_cameras(step, dtype, count):
    cameras = '''<camera pos="0 0 1" resolution="17 9" fovy="90"/>
                 <camera pos="1 0 2" xyaxes="0 1 0 -1 0 0" resolution="17 9" fovy="90"/>'''
    lights = '''<body pos="0 0 2"><joint type="slide" axis="1 0 0"/>
                <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                <light type="point" diffuse="1 1 1" specular="0 0 0" attenuation="1 .5 .25"/></body>'''
    states = np.linspace(-2, 2, count)
    model, data = frame(dtype, lights, cameras, states=states)
    np.testing.assert_array_equal(data.raster_geomid, 0)
    rows, cols = np.indices((9, 17))
    right, up = (cols - 8) * 2 / 9, (4 - rows) * 2 / 9
    world_x = np.stack((right, 1 - 2 * up))
    world_y = np.stack((up, 2 * right))
    distance = np.sqrt((world_x - states[:, None, None, None])**2 + world_y**2 + 4)
    strength = 2 / distance / (1 + .5 * distance + .25 * distance**2)
    check(step.run(model, data).raster_rgb, strength[..., None] * COLOR, dtype)


def test_rotating_spot(step, dtype):
    lights = '''<body pos="0 0 2"><joint axis="0 1 0"/>
                <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                <light type="spot" dir="0 0 -1" cutoff="60" exponent="2"
                       diffuse="1 1 1" specular="0 0 0"/></body>'''
    model, data = frame(dtype, lights, states=[0, np.pi / 4, np.pi / 2, np.pi])
    check(step.run(model, data).raster_rgb[:, 0, 0, 0], np.outer([1, .5, 0, 0], COLOR), dtype)


def test_mixed_moving_surface_and_lights(step, dtype):
    cameras = '''<camera pos="0 0 3" resolution="1 1"/><camera pos="2 0 3" resolution="1 1"/>'''
    body = '''<body pos="0 0 .5"><joint type="slide" axis="1 0 0"/>
              <geom type="sphere" size=".5" rgba="1 .25 .5 1"/>
              <light type="point" pos="0 0 1.5" attenuation="0 0 1" diffuse="1 1 1" specular="0 0 0"/>
              </body>'''
    states = [2, 0, 1, -1, 2, 4, 0]
    model, data = frame(dtype, SUN + body, cameras, states=states)
    lateral = np.subtract.outer(states, [0, 2])
    sphere = lateral == 0
    np.testing.assert_array_equal(data.raster_geomid[:, :, 0, 0], sphere.astype(np.int32))
    albedo = np.where(sphere[..., None], [1., .25, .5], COLOR)
    point = np.where(sphere, 1., 2 / (4 + lateral**2)**1.5)
    expected = albedo * ([1., .5, .25] + point[..., None])
    check(step.run(model, data).raster_rgb[:, :, 0, 0], expected, dtype)


def test_multilight_decomposition(step, dtype):
    lights = SUN + '''<light type="point" pos="0 0 2" attenuation="0 1 0" diffuse="1 1 1" specular="0 0 0"/>
        <light type="spot" pos="0 0 1" dir="0 0 -1" diffuse=".5 1 1" specular="0 0 0" ambient=".5 0 0"/>
        <light type="directional" active="false" diffuse="1 1 1" ambient="1 1 1"/>'''
    model, data = frame(dtype, lights)
    parts = []
    for index, expected in enumerate(([.25] * 3, COLOR / 2, COLOR)):
        single = replace(model, arrays={**model.arrays, 'light_active': np.arange(4) == index})
        part = step.run(single, data).raster_rgb[0, 0, 0, 0]
        check(part, expected, dtype)
        parts.append(part)
    total = step.run(model, data).raster_rgb[0, 0, 0, 0]
    check(total, [.625, 1., 1.75], dtype)
    np.testing.assert_array_equal(total, np.sum(parts, axis=0))


def test_material_view_and_geom_override(step, dtype):
    asset = '<asset><material name="coat" rgba=".5 .25 0 1" specular=".5" shininess=".015625"/></asset>'
    geoms = '''<geom type="plane" size="0 0 .1" material="coat"/>
               <geom type="sphere" pos="3 0 0" size=".5" material="coat" rgba="0 1 0 1"/>'''
    cameras = CAMERA + '''<camera pos=".8 0 .6" xyaxes=".6 0 -.8 0 1 0" resolution="1 1"/>
                          <camera pos="3 0 1" resolution="1 1"/>'''
    sun = '<light type="directional" dir="0 0 -1" diffuse="1 1 1" specular="1 0 0"/>'
    model, data = frame(dtype, sun, cameras, geoms, asset)
    np.testing.assert_array_equal(data.raster_geomid.ravel(), [0, 0, 1])
    check(step.run(model, data).raster_rgb[0, :, 0, 0], [[1, .25, 0], [.9, .25, 0], [.5, 1, 0]], dtype)


def test_background_and_backface(step, dtype):
    camera = '<camera pos="0 0 2" resolution="3 1" fovy="90"/>'
    sphere = '<geom type="sphere" size=".5" rgba="1 1 1 1"/>'
    model, data = frame(dtype, SUN, camera, sphere, states=[0, 0])
    np.testing.assert_array_equal(data.raster_geomid[:, 0, 0], [[-1, 0, -1]] * 2)
    data.raster_normal[data.raster_geomid == -1] = np.nan
    data.raster_normal[1, 0, 0, 1] *= -1
    expected = np.zeros((2, 1, 1, 3, 3), dtype)
    expected[0, 0, 0, 1] = [1, .5, .25]
    np.testing.assert_array_equal(step.run(model, data).raster_rgb, expected, strict=True)


@pytest.mark.parametrize('options', [dict(), dict(lights=SUN, geoms=''), dict(lights=SUN, cameras=''),
                                     dict(lights=SUN, states=[]), dict(lights='<light active="false"/>')])
def test_empty_or_unlit(step, dtype, options):
    model, data = frame(dtype, **options)
    np.testing.assert_array_equal(step.run(model, data).raster_rgb, np.zeros_like(data.raster_rgb), strict=True)


MIXED = SUN + '''<light type="point" pos="0 0 2" attenuation="0 1 0" diffuse="1 1 1" specular="0 0 0"/>
    <light type="spot" pos="0 0 1" dir="0 0 -1" diffuse=".5 1 1" specular="0 0 0" ambient=".5 0 0"/>
    <light type="directional" active="false" diffuse="1 1 1" ambient="1 1 1"/>'''
POINT = '<light type="point" pos="0 0 2" diffuse="1 1 1" attenuation="1 .5 .25" specular="0 0 0"/>'
CAMERAS = '''<camera pos="0 0 1" resolution="17 9" fovy="90"/>
    <camera pos="1 0 2" xyaxes="0 1 0 -1 0 0" resolution="17 9" fovy="90"/>'''
COAT = '<asset><material name="coat" rgba=".5 .25 0 1" specular=".5" shininess=".015625"/></asset>'
SURFACES = '''<geom type="plane" size="0 0 .1" material="coat"/>
    <geom type="sphere" pos="3 0 0" size=".5" material="coat" rgba="0 1 0 1"/>'''
SCENES = {
    'reduction': dict(lights=MIXED),
    'cameras': dict(lights=POINT, cameras=CAMERAS),
    'material': dict(lights='<light type="directional" dir="0 0 -1" diffuse="1 1 1" specular="1 0 0"/>',
                     cameras=CAMERA + '<camera pos=".8 0 .6" xyaxes=".6 0 -.8 0 1 0" resolution="1 1"/>',
                     asset=COAT, geoms=SURFACES),
    'tail': dict(lights=SUN, cameras='<camera pos="0 0 2" resolution="33 9"/>', geoms=PLANE),
    'disabled': dict(lights='<light active="false" ambient="1 1 1"/>'),
}


def _compile(leaf, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] <= leaf.instructions['DMA']
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    output = work / 'value_output_0-birsim.npy'

    def replay(batch):
        for name, array in zip(leaf.input_names, batch, strict=True):
            np.save(work / f'{name}.npy', array)
        output.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return np.load(output)

    return first, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=SCENES)
def scene(request, level, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.render_light_step import kernel as render_light_step
    from tests.support.kernel_contract_checks import simulator_only

    case = request.param
    model, source = frame(np.float32, **SCENES[case])
    group = 2 if case == 'material' else 1
    leaf = render_light_step.build(model, group)
    assert render_light_step.BINDING is BINDING and leaf.writes == ('raster_rgb',)
    assert leaf.reads == BINDING.reads and leaf is render_light_step.build(model, group)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    replay = None

    def run(data):
        nonlocal replay
        if level == 'nki':
            with simulator_only():
                if group == 1:
                    result, info = _conv.run_segment(model, data, BINDING.segment)
                    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
                        'render_light_step', 'kernel')
                else:
                    result = leaf.simulate(data)
            assert all(getattr(result, name) is getattr(data, name) for name in BINDING.reads)
            return result.raster_rgb
        chunks = []
        for args in leaf.batches(data):
            if replay is None:
                output, replay = _compile(leaf, args, tmp_path_factory.mktemp(case))
            else:
                output = replay(args)
            chunks.append(output.reshape(128 * group, *data.raster_rgb.shape[1:]))
        return np.concatenate(chunks)[:data.nenv]

    return case, model, source, run


@pytest.mark.parametrize('count', [1, 7, 129])
def test_frame(scene, count):
    case, model, source, run = scene
    data = source.replace(nenv=count, **{field.name: np.repeat(getattr(source, field.name), count, axis=0)
                                        for field in fields(source) if field.name not in ('nenv', 'dtype')})
    data.raster_rgb.fill(np.nan)
    env = np.arange(count)
    if case == 'reduction':
        data.light_xdir[:, -1] = np.nan
        data.light_xdir[env % 2 == 1, 0] *= -1
        data.light_xdir[env % 3 == 2, 2] *= -1
        data.light_xpos[:, 1, 2] += env / 64
    elif case == 'cameras':
        data.light_xpos[:, 0, 0] = np.linspace(-2, 2, count)
        data.cam_xpos[:, 1, 1] += env / 128
        data.raster_depth[::3, 1] *= .75
    elif case == 'material':
        data.raster_geomid[1::2] = 1
        data.raster_geomid[-1, 1] = 1
        data.raster_depth[2::4] = 0
    elif case == 'tail':
        data.raster_geomid[..., ::3] = -1
        data.raster_normal[data.raster_geomid == -1] = np.nan
        data.raster_depth[..., 1::5] = -1
        data.raster_normal[1::2, ..., 2] *= -1
        data.raster_normal[-1, 0, -1, -1] = (0, 0, 1)
    before = {name: getattr(data, name).copy() for name in BINDING.reads}
    expected = numpy_ref.run(model, data).raster_rgb
    actual = run(data)
    check(actual, expected, np.float32)
    assert np.isnan(data.raster_rgb).all()
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(data, name), original, strict=True)
    if case == 'reduction':
        check(actual[0, 0, 0, 0], [.625, 1., 1.75], np.float32)
        if count > 1:
            assert not np.array_equal(actual[0], actual[-1])
        if count == 7:
            for name, lamp in [('light_xdir', 0), ('light_xdir', 2), ('light_xpos', 1)]:
                pose = getattr(data, name).copy()
                pose[0, lamp] *= -1 if name == 'light_xdir' else 2
                changed = data.replace(**{name: pose})
                observed = run(changed)
                check(observed, numpy_ref.run(model, changed).raster_rgb, np.float32)
                assert not np.array_equal(observed[0], actual[0])
                np.testing.assert_array_equal(observed[1:].view('u4'), actual[1:].view('u4'))
    elif case == 'cameras':
        assert not np.array_equal(actual[:, 0], actual[:, 1])
        if count > 1:
            assert not np.array_equal(actual[0], actual[-1])
    elif case == 'material':
        check(actual[0, 0, 0, 0], [1, .25, 0], np.float32)
        highlight = .4 if data.raster_depth[-1, 1, 0, 0] > 0 else 0.
        check(actual[-1, 1, 0, 0], [highlight, 1, 0], np.float32)
    elif case == 'tail':
        np.testing.assert_array_equal(actual[-1, 0, -1, -1], [.25] * 3)
    else:
        np.testing.assert_array_equal(actual, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('options', [dict(), dict(lights=SUN, geoms=''), dict(lights=SUN, cameras=''),
                                     dict(lights=SUN, states=[])])
def test_nki_empty(options):
    from neuron_sim.render.lighting.render_light_step import kernel as render_light_step

    model, data = frame(np.float32, **options)
    result = render_light_step.build(model).simulate(data)
    np.testing.assert_array_equal(result.raster_rgb, numpy_ref.run(model, data).raster_rgb, strict=True)
