"""Scalar pixel and exact closed-form checks for material lighting.

Then real NKI launches and physical trn2 BIR replays compared with float32 lighting.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.render.core.material_lighting.reference import material_lighting
from neuron_sim.render.core.material_lighting.reference import material_lighting as reference
from neuron_sim.render.lighting.shadow_filter.reference import shadow_filter
from neuron_sim.render.texture.texture_mip_sample.reference import sample_texture_mip
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

DIR = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
POINT = mujoco.mjtLightType.mjLIGHT_POINT
SPOT = mujoco.mjtLightType.mjLIGHT_SPOT


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, kinds=(DIR,), shape=(1,)):
    count = len(kinds)
    pose = (shape[0], count, 3)
    return dict(
        position=np.zeros((*shape, 3), dtype),
        normal=np.tile(np.array([0, 0, 1], dtype), (*shape, 1)),
        view=np.tile(np.array([0, 0, 3], dtype), (*shape, 1)),
        valid=np.ones(shape, bool),
        base_rgb=np.ones((*shape, 3), dtype),
        mat_specular=np.full(shape, 0.5, dtype),
        mat_shininess=np.full(shape, 0.25, dtype),
        texture_rgb=np.zeros((*shape, 3), dtype),
        sampled=np.zeros(shape, bool),
        visibility=np.ones((*shape, count), dtype),
        ambient=np.zeros(3, dtype),
        light_xpos=np.broadcast_to(np.array([0, 0, 2], dtype), pose).copy(),
        light_xdir=np.broadcast_to(np.array([0, 0, -1], dtype), pose).copy(),
        light_active=np.ones(count, bool),
        light_type=np.array(kinds, np.int32),
        light_diffuse=np.ones((count, 3), dtype),
        light_specular=np.ones((count, 3), dtype),
    )


def check(inputs, expected):
    valid = inputs['valid'].copy()
    with np.errstate(all='raise'):
        rgb, mask = material_lighting(**inputs)
    np.testing.assert_array_equal(mask, valid, strict=True)
    np.testing.assert_array_equal(rgb, np.asarray(expected, inputs['position'].dtype), strict=True)


def unit(vector):
    length = math.hypot(*vector)
    return [value / length for value in vector] if length else [0, 0, 0]


def pixels(data):
    """Evaluate directional and unattenuated point lights, one hit and channel at a time."""
    result = np.zeros(data['position'].shape, np.float64)
    for pixel in np.ndindex(data['valid'].shape):
        if not data['valid'][pixel]:
            continue
        env = pixel[0]
        point = data['position'][pixel].tolist()
        normal = data['normal'][pixel].tolist()
        eye = unit(data['view'][pixel].tolist())
        for channel in range(3):
            base = float(data['base_rgb'][*pixel, channel])
            if data['sampled'][pixel]:
                base *= float(data['texture_rgb'][*pixel, channel])
            color = base * float(data['ambient'][channel])
            for index, kind in enumerate(data['light_type']):
                if not data['light_active'][index]:
                    continue
                if kind == DIR:
                    source = [-value for value in data['light_xdir'][env, index].tolist()]
                else:
                    assert kind == POINT
                    pos = data['light_xpos'][env, index].tolist()
                    source = unit([pos[axis] - point[axis] for axis in range(3)])
                incident = math.sumprod(normal, source)
                if incident <= 0:
                    continue
                bisector = unit([source[axis] + eye[axis] for axis in range(3)])
                shine = 0
                if any(eye) and any(bisector):
                    angle = max(0, math.sumprod(normal, bisector))
                    shine = float(data['mat_specular'][pixel]) * angle ** (128 * float(data['mat_shininess'][pixel]))
                direct = base * incident * float(data['light_diffuse'][index, channel])
                direct += shine * float(data['light_specular'][index, channel])
                color += float(data['visibility'][*pixel, index]) * direct
            result[*pixel, channel] = color
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_multilight_cameras(dtype, nenv):
    shape = (nenv, 2, 2, 3)
    data = scene(dtype, (DIR, POINT, DIR), shape)
    env, camera, row, col = np.indices(shape)
    data['ambient'][:] = [0.25, 0.5, 0.125]
    data['light_diffuse'][:] = [[1, 0.5, 0], [0, 0.25, 1], [0.5, 0, 0.25]]
    data['light_specular'][:] = [[0, 1, 0.5], [1, 0, 0.25], [0.25, 0.5, 0]]
    data['light_xdir'][1::2, 2] = [0, 0, 1]
    data['light_xpos'][::3, 1, 2] = 1
    data['position'][..., 2] = col
    data['view'][:, 1] = [0, 0, -2]
    data['normal'][:, :, 1] = [0, 0, -1]
    data['valid'][:] = (col != 2) | (row == 0)
    data['sampled'][:] = col != 0
    data['texture_rgb'][:] = [0, 0.25, 0.75]
    data['base_rgb'][..., 0] = (env + 1) / 256
    data['mat_specular'][:] = (col + 1) / 4
    data['visibility'][..., 0] = (env + row + col) % 4 / 4
    data['visibility'][..., 1] = 0.5
    data['visibility'][..., 2] = 1 - camera / 4
    check(data, pixels(data))
    data['visibility'][:] = data['visibility'][..., ::-1].copy()
    check(data, pixels(data))


def test_shadow_binding(dtype):
    data = scene(dtype, (DIR, DIR), (1, 3))
    data['visibility'][:] = [[0.25, 0.75], [1, 0], [0, 1]]
    data['light_diffuse'][:] = [[2, 0, 0], [0, 1, 0]]
    data['light_specular'][:] = [[0, 0, 1], [0, 0, 0.5]]
    check(data, [[[0.5, 0.75, 0.3125], [2, 0, 0.5], [0, 1, 0.25]]])


@pytest.mark.parametrize('kinds', [(), (DIR,), (POINT, DIR, SPOT)])
def test_ambient_once(dtype, kinds):
    data = scene(dtype, kinds)
    data['ambient'][:] = [1, 0.5, 0.25]
    data['base_rgb'][:] = [0.5, 1, 0.5]
    data['sampled'][:] = True
    data['texture_rgb'][:] = [0.25, 0.5, 0.75]
    data['visibility'][:] = 0
    check(data, [[0.125, 0.25, 0.09375]])


def test_texture_excludes_specular(dtype):
    data = scene(dtype, shape=(1, 3))
    data['base_rgb'][:] = [1, 0.5, 0.25]
    data['texture_rgb'][:] = [[0, 0, 0], [0.25, 0.5, 1], [np.nan] * 3]
    data['sampled'][:] = [True, True, False]
    check(data, [[[0.5, 0.5, 0.5], [0.75, 0.75, 0.75], [1.5, 1, 0.75]]])


def test_background(dtype):
    data = scene(dtype, (DIR, POINT), (1, 3))
    data['valid'][:] = [False, True, False]
    for name in ('position', 'normal', 'view', 'base_rgb', 'mat_specular', 'mat_shininess', 'visibility'):
        data[name][0, 2] = np.nan
    data['ambient'][:] = 0.25
    check(data, [[[0, 0, 0], [3.25] * 3, [0, 0, 0]]])


@pytest.mark.parametrize('kind', [DIR, POINT, SPOT])
def test_light_gates(dtype, kind):
    data = scene(dtype, (kind, kind), (1, 4))
    data['light_active'][1] = False
    data['normal'][0, 1:] = [[0, 0, -1], [1, 0, 0], [0, 0, 1]]
    data['mat_shininess'][:] = 0
    data['visibility'] = np.array([[[True, True], [True, True], [True, True], [False, True]]])
    check(data, [[[1.5] * 3, [0] * 3, [0] * 3, [0] * 3]])


@pytest.mark.parametrize('kind', [POINT, SPOT])
def test_distance(dtype, kind):
    data = scene(dtype, (kind,), (1, 3))
    data['position'][0, :, 2] = [0, 1, 2]
    data['light_attenuation'] = np.array([[0, 2, 1]], dtype)
    check(data, [[[0.1875] * 3, [0.5] * 3, [0] * 3]])
    data['light_attenuation'][:] = 0
    check(data, np.zeros((1, 3, 3)))


@pytest.mark.parametrize(('cutoff', 'expected'), [(45, 0), (90, 0.375), (180, 1.5)])
def test_spot(dtype, cutoff, expected):
    data = scene(dtype, (SPOT,))
    data['light_xdir'][:] = [math.sqrt(0.75), 0, -0.5]
    data['light_cutoff'] = np.array([cutoff], dtype)
    data['light_exponent'] = np.array([2], dtype)
    check(data, [[expected] * 3])


def test_shininess_and_camera(dtype):
    data = scene(dtype, shape=(1, 5))
    data['light_diffuse'][:] = 0
    data['normal'][:] = [math.sqrt(0.75), 0, 0.5]
    data['mat_shininess'][:] = [0, 1 / 128, 4 / 128, 0, 0]
    data['view'][0, 3:] = [[0, 0, 0], [0, 0, -1]]
    check(data, [[[0.5] * 3, [0.25] * 3, [0.03125] * 3, [0] * 3, [0] * 3]])


def test_oblique_cameras(dtype):
    data = scene(dtype, (POINT,), (1, 2))
    data['light_xpos'][:] = [3, 0, 4]
    data['view'][:] = [[-3, 0, 4], [3, 0, 4]]
    data['mat_shininess'][:] = 1 / 128
    data['light_diffuse'][:] = [1, 0, 0]
    data['light_specular'][:] = [0, 1, 0]
    check(data, [[[0.8, 0.5, 0], [0.8, 0.4, 0]]])


def test_connected_samples(dtype):
    data = scene(dtype, (DIR, DIR), (1, 2))
    maps = np.array([[[1, 0], [0, 0]], [[1, 1], [0, 1]]], dtype)
    matrix = np.tile(np.eye(4, dtype=dtype), (2, 1, 1))
    shadow = shadow_filter(data['position'], matrix, maps, 0, data['valid'])
    data['visibility'] = shadow.visibility
    chain = [np.zeros((2, 2, 3), dtype), np.array([[[1, 0.5, 0]]], dtype)]
    data['texture_rgb'], data['sampled'] = sample_texture_mip(
        [[(2, 2), (1, 1)]], [chain], np.array([[0, -1]]), np.zeros((1, 2, 2), dtype),
        np.full((1, 2), 0.5, dtype), data['valid'],
    )
    data['light_diffuse'][:] = [[1, 0, 0], [0, 1, 0]]
    check(data, [[[0.625, 0.6875, 0.5], [0.75, 1.25, 0.5]]])


CASES = {
    'ambient': (), 'directional': (DIR,), 'point': (POINT,), 'spot': (SPOT,),
    'mixed': (DIR, POINT, SPOT, DIR), 'switched': (DIR, POINT, SPOT, DIR),
    'oblique': (POINT, DIR), 'nonfinite': (DIR, DIR),
}


def frame(case, nenv):
    kinds = CASES[case]
    count = len(kinds)
    inputs = scene(np.float32, kinds, (nenv, 2, 3))
    env, camera, pixel = np.indices(inputs['valid'].shape)
    inputs['ambient'][:] = (.25, .5, .125)
    inputs['base_rgb'][..., 0] = (env % 257 + 1) / 128
    inputs['base_rgb'][..., 1] = .5 + camera / 4
    inputs['texture_rgb'][:] = [[0, .5, 1], [.25, 2, .75], [0, 0, 0]]
    inputs['sampled'][:] = pixel != 1
    inputs['texture_rgb'][:, :, 1] = np.nan
    inputs['view'][:, 1] = [[1, 0, 1], [0, 0, -1], [0, 0, 0]]
    inputs['mat_shininess'][:, 1] = [2.5 / 128, 0, 0]
    inputs['normal'][:, 0, 1, 2] = -1
    inputs['valid'][:, 0, 2] = False
    inputs['base_rgb'][:, 0, 2] = np.nan
    for index in range(count):
        inputs['light_diffuse'][index] = (1, .5, .25) if index % 2 else (.5, .25, 1)
        inputs['light_specular'][index] = (.25, .5, 1) if index % 2 else (1, .25, .125)
        inputs['visibility'][..., index] = (env + camera + pixel + index + 1) % 5 / 4
    if case == 'directional':
        inputs['visibility'] = inputs['visibility'] > .25
        inputs['visibility'][:, 0, 0] = True
    if case in ('mixed', 'switched', 'point', 'spot'):
        inputs['light_attenuation'] = np.tile(np.array([1, .25, .125], np.float32), (count, 1))
        inputs['position'][:, 1, 1, 2] = 2
        inputs['position'][:, 1, 2, 2] = 4
        inputs['light_xpos'][1::2, :, 2] = 3
    if case in ('mixed', 'switched'):
        inputs['light_active'][:] = [case == 'mixed', True, True, False]
        inputs['light_xdir'][:, -1] = np.nan
        inputs['visibility'][..., -1] = np.nan
        inputs['light_xdir'][:, 2] = [.8, 0, -.6]
        inputs['light_cutoff'] = np.full(count, 65 if case == 'mixed' else 45, np.float32)
        inputs['light_exponent'] = np.full(count, 2.5, np.float32)
        if case == 'switched':
            inputs['light_diffuse'][1] = [2, 0, 1]
            inputs['light_attenuation'][1] = [2, 0, 0]
    if case == 'oblique':
        rng = np.random.default_rng(130)
        inputs['position'][:] = rng.uniform(-1, 1, inputs['position'].shape)
        inputs['view'][:] = rng.uniform(-1, 1, inputs['view'].shape)
        inputs['mat_shininess'][:] = rng.uniform(.001, .08, pixel.shape)
        inputs['light_xdir'][:, 1] = [0, .6, -.8]
    if case == 'nonfinite':
        inputs['base_rgb'][-1, 0, 0] = [np.nan, np.inf, -np.inf]
        inputs['visibility'][-1, 0, 0] = 1
        inputs['texture_rgb'][-1, 0, 0] = 1
        inputs['view'][:, 0, 2] = np.nan
    return inputs


def compare(actual, bits, expected, label):
    target, valid = expected
    np.testing.assert_array_equal(bits, valid.astype(np.int32), strict=True)
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(actual[target == 0], target[target == 0], strict=True)
    ratio = np.zeros(target.shape, np.float64)
    expected64 = target[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - expected64) / (1 + np.abs(expected64))
    location = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{label} ratio={ratio.max():.10g} env={location[0]} index={tuple(map(int, location[1:]))}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def compiled(leaf, data, folder, expected):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    args = next(leaf.batches(data))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] <= leaf.instructions['DMA']
    compare(first[0].reshape(-1, 2, 3, 3)[:1], first[1].reshape(-1, 2, 3)[:1], expected, 'compile')
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    driver = compiler / 'starfish/bin/walrus_driver'
    tables = compiler / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(*ports):
        for name, value in zip(leaf.input_names, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=CASES)
def program(level, request, tmp_path_factory):
    from neuron_sim.render.core.material_lighting import kernel as lighting
    from neuron_sim.runtime import conv as _conv

    case = request.param
    inputs = frame(case, 1)
    model, data = lighting.bind(**inputs)
    leaf = lighting.build(model, G=2 if case == 'switched' else 1)
    assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
    launch = leaf.simulate_batch if level == 'level1' else compiled(
        leaf, data, tmp_path_factory.mktemp(case), reference(**inputs))
    return case, leaf, launch


def run(program, inputs):
    from neuron_sim.render.core.material_lighting import kernel as lighting

    case, leaf, launch = program
    _, data = lighting.bind(**inputs)
    results = [launch(*ports) for ports in leaf.batches(data)]
    assert len(results) == (data.nenv + 128 * leaf.G - 1) // (128 * leaf.G)
    rgb, bits = (np.concatenate(parts) for parts in zip(*results, strict=True))
    actual = rgb.reshape(-1, 2, 3, 3)[:data.nenv]
    compare(actual, bits.reshape(-1, 2, 3)[:data.nenv], reference(**inputs), f'{case} E={data.nenv}')
    return actual


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_material(program, nenv):
    case = program[0]
    inputs = frame(case, nenv)
    before = run(program, inputs)
    if case == 'ambient':
        np.testing.assert_array_equal(before[0, 0, 0], np.array([0, .125, .125], np.float32), strict=True)
    if case == 'directional':
        np.testing.assert_array_equal(before[0, 0, 0], np.array([.5, .3125, 1.1875], np.float32), strict=True)
    if case == 'mixed':
        inputs['texture_rgb'][:, :, 1] = 8
        inputs['visibility'][..., -1] = 1
        inputs['light_xdir'][:, -1] = [0, 0, -1]
        np.testing.assert_array_equal(run(program, inputs), before, strict=True)
    if case == 'nonfinite':
        assert np.isnan(before[-1, 0, 0, 0]) and np.isposinf(before[-1, 0, 0, 1]) and np.isneginf(before[-1, 0, 0, 2])
        return
    inputs['texture_rgb'][-1, 0, 0, 1] = 1
    textured = run(program, inputs)
    changed = np.zeros_like(before, bool)
    changed[-1, 0, 0, 1] = True
    np.testing.assert_array_equal(textured != before, changed)
    if case in ('mixed', 'directional', 'point', 'spot'):
        inputs['visibility'][-1, 0, 0, 0] = 1
        lit = run(program, inputs)
        inputs['visibility'][-1, 0, 0, 0] = 0
        shadow = run(program, inputs)
        changed[-1, 0, 0] = True
        np.testing.assert_array_equal(lit != shadow, changed)
        inputs['visibility'][-1, 0, 0, 0] = 1
        if CASES[case][0] == DIR:
            inputs['light_xdir'][-1, 0, 2] = 1
        else:
            inputs['light_xpos'][-1, 0, 2] = -1
        moved = run(program, inputs)
        np.testing.assert_array_equal(moved[:-1], lit[:-1], strict=True)
        np.testing.assert_array_equal(moved[-1, 0, 0], shadow[-1, 0, 0], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('enabled', [False, True])
def test_level1_no_direct_response(enabled):
    from neuron_sim.render.core.material_lighting import kernel as lighting

    inputs = scene(np.float32, (POINT, SPOT), (7, 3))
    inputs['light_active'][:] = enabled
    inputs['light_attenuation'] = np.array([[0, 0, 0], [-1, 0, 0]], np.float32)
    inputs['ambient'][:] = [.25, .5, .75]
    inputs['valid'][:, -1] = False
    if not enabled:
        inputs['light_xpos'][:] = np.nan
    rgb, valid = lighting.material_lighting(**inputs)
    np.testing.assert_array_equal(rgb, inputs['valid'][..., None] * inputs['ambient'], strict=True)
    np.testing.assert_array_equal(valid, inputs['valid'], strict=True)
    assert not np.shares_memory(valid, inputs['valid'])
