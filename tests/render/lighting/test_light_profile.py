"""Replay the same light-profile program with changing runtime fields, then closed forms and scalar angular integration for light profiles.
"""

import math
import subprocess
from importlib.metadata import distribution
from math import tau
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.lighting.light_profile.reference import shade
from tests.support import compiled
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


def frame(envs=7, grid=(4, 7)):
    data = scene(np.float32, (envs, 2, 3), 3, grid)
    data['profile'][:] = np.arange(data['profile'].size).reshape(data['profile'].shape) / 16 + .25
    return data


def _compile(kernel, inputs, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert compiler['instruction_counts'](folder)['GATHER'] > 0
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = distribution('neuronx-cc').locate_file('neuronxcc')
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(3)]

    def replay(*arrays):
        for name, value in zip(kernel.reads, arrays, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, timeout=45)
        return tuple(np.load(path) for path in outputs)

    for original, repeated in zip(first, replay(*inputs), strict=True):
        np.testing.assert_array_equal(repeated, original, strict=True)
    return replay


def _check(name, actual, expected, terms=None):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    error = abs(actual.astype(np.float64) - expected)
    magnitude = abs(expected.astype(np.float64)) if terms is None else abs(terms.astype(np.float64)).sum(axis=-1)
    ratio = error / (LIMIT * (1 + magnitude))
    worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio[worst] <= 1, (name, worst, actual[worst], expected[worst])
    np.testing.assert_array_equal(actual[expected == 0], 0)


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.lighting.light_profile import kernel as light_profile

    programs = {}

    def execute(data):
        spec, bound = light_profile.bind(**data)
        if spec not in programs:
            kernel = light_profile.build(spec)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            launch = kernel.simulate_batch
            if request.param == 'level2':
                launch = _compile(kernel, next(kernel.batches(bound)), tmp_path_factory.mktemp('profile'))
            programs[spec] = kernel, launch
        kernel, launch = programs[spec]
        batches = [launch(*inputs) for inputs in kernel.batches(bound)]
        assert len(batches) == (bound.nenv + 127) // 128
        reference = shade(**data)
        results = []
        for name, expected, chunks in zip(kernel.writes, reference, zip(*batches, strict=True), strict=True):
            width = 1 if name == 'irradiance' else spec.lights
            assert all(tile.shape == (128, 1, spec.receivers, width) for tile in chunks)
            actual = np.concatenate(chunks)[:bound.nenv].reshape(expected.shape)
            _check(name, actual, expected, reference.per_light if name == 'irradiance' else None)
            results.append(actual)
        return light_profile.ProfileShading(*results)

    return execute


@pytest.mark.parametrize('envs,grid', [(1, (4, 7)), (7, (1, 5)), (7, (5, 1)), (129, (4, 7)), (2049, (4, 7))])
def test_dynamic_batch(run, envs, grid):
    data = frame(envs, grid)
    rng = np.random.default_rng(551)
    for name in ('pnt', 'normal', 'light_xpos'):
        data[name][:] = rng.normal(size=data[name].shape)
    data['profile'][:] = rng.uniform(.1, 1.5, data['profile'].shape)
    data['light_xmat'][:] = np.linalg.qr(rng.normal(size=data['light_xmat'].shape))[0]
    data['valid'][:, 0, 1] = False
    data['light_valid'][1::3, 1] = False
    run(data)


@pytest.mark.parametrize('turn', [1 / 16, 1 / 1024, 1 / 65536])
def test_kernel_seam(run, turn):
    data = frame(1)
    data['light_valid'] = [True, False, False]
    data['profile'][0] = [2, 4, 1, 3, 5, 6, 8]
    offset = np.tan(tau * turn)
    data['pnt'][..., 1] = [-offset, 0, offset]
    data['pnt'][:, 1, :, 0] = -1
    values = run(data).intensity[0, 0, :, 0]
    _check('analytic seam', values, np.array([2 + 42 * turn, 2, 2 + 14 * turn], np.float32))
    assert values[0] > values[2] > values[1] == 2


def test_kernel_rotated_poles(run):
    data = frame()
    data['light_xmat'][:, 0] = [[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]]
    data['pnt'][:] = [[[3, 0, 4], [-3, 0, -4], [0, 0, 1]], [[0, 0, -1], [0, 1, 0], [0, -1, 0]]]
    data['normal'] = -data['pnt']
    values = run(data).intensity
    np.testing.assert_array_equal(values[:, 0, :2, 0], np.broadcast_to(data['profile'][0, [0, -1], 0], (7, 2)))


def test_pole_cutoff(run):
    data = frame(1)
    data['pnt'][..., 0] = 0
    data['pnt'][..., 1] = np.finfo(np.float32).eps * np.array([.5, 1, 2])
    data['pnt'][..., 2] = [[1], [-1]]
    values = run(data).intensity[0, :, :, 0]
    np.testing.assert_array_equal(values[:, 0], data['profile'][0, [0, -1], 0])
    np.testing.assert_array_equal(values[:, 0], values[:, 1])
    assert (values[:, 2] > values[:, 1]).all()


def test_single_light(run):
    data = scene(np.float32, (7,), 1, (1, 1))
    data['light_valid'] = True
    data['profile'].fill(3)
    data['pnt'][:, 0] = np.arange(1, 8)
    result = run(data)
    np.testing.assert_array_equal(result.intensity, 3)
    np.testing.assert_array_equal(result.irradiance, result.per_light[:, 0])


def test_distance_and_sum(run):
    data = frame()
    data['light_xpos'][..., 0] = [0, -1, -3]
    data['profile'][:] = np.array([2, 12, 32])[:, None, None]
    result = run(data)
    _check('analytic sum', result.irradiance, np.full_like(result.irradiance, 7))


def test_normal_and_coincidence(run):
    data = frame()
    data['normal'][:, 0] = [[0, 0, 0], [1, 0, 0], [-3, 4, 0]]
    data['pnt'][:, 1, 0] = 0
    data['valid'][:, 1, 1] = False
    result = run(data)
    assert (result.intensity[:, 0] > 0).all()
    np.testing.assert_array_equal(result.per_light[:, 0, :2], 0)
    np.testing.assert_array_equal(result.intensity[:, 1, :2], 0)


def test_kernel_invalid_isolation(run):
    data = frame()
    data['light_xpos'][0, 0] = np.inf
    data['light_xmat'][1, 1, 0, 0] = -1
    data['light_xmat'][2, 1] = 0
    data['light_xmat'][3, 0] = np.nan
    data['profile'][2, -1, -1] = np.nan
    data['pnt'][4, 1, 1] = np.nan
    data['normal'][5, 0, 2] = -np.inf
    result = run(data)
    np.testing.assert_array_equal(result.intensity[..., 2], 0)
    assert (result.irradiance[6] > 0).all()


def test_rebind(run):
    data = frame(129)
    initial = run(data)
    data['light_xpos'][:, 0, 1] = np.linspace(-1, 1, 129)
    data['light_xmat'][:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data['normal'][:, 1] = [0, 1, 0]
    data['profile'][2] *= 2
    changed = run(data)
    assert (changed.intensity[-1, 0, 0] != initial.intensity[-1, 0, 0]).all()
    assert changed.irradiance[-1, 1, 0] != changed.irradiance[0, 1, 0]


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_empty_sum(level, tmp_path):
    from nki import _config

    from neuron_sim.render.lighting.light_profile import kernel as light_profile

    data = scene(np.float32, (7, 2), 0)
    expected = shade(**data)
    if level == 'level1':
        actual = light_profile.shade(**data)
        for output, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(output, reference, strict=True)
    else:
        spec, bound = light_profile.bind(**data)
        kernel = light_profile.build(spec)
        compiler = compiled.namespace()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, output = compiler['compile_trn2'](kernel.function, *next(kernel.batches(bound)),
                                                    artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        resources(tmp_path)
        np.testing.assert_array_equal(output[:7, 0, :, 0], expected.irradiance, strict=True)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, shape=(1,), count=1, grid=(3, 4)):
    lights = (shape[0], count)
    return dict(
        pnt=np.full((*shape, 3), [1, 0, 0], dtype), normal=np.full((*shape, 3), [-2, 0, 0], dtype),
        valid=np.ones(shape, bool), light_xpos=np.zeros((*lights, 3), dtype),
        light_xmat=np.broadcast_to(np.eye(3, dtype=dtype), (*lights, 3, 3)).copy(),
        profile=np.ones((count, *grid), dtype), light_valid=np.ones(lights, bool),
    )


def check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape and actual.dtype == dtype
    assert np.isfinite(actual).all()
    error = abs(actual.astype(np.float64) - expected) / (1 + abs(expected))
    ratio = error.max(initial=0) / (16 * np.finfo(dtype).eps)
    assert ratio <= 1
    np.testing.assert_array_equal(actual[expected == 0], 0)


def scalar(data, index, lamp):
    key = (index[0], lamp)
    if not data['valid'][index] or not data['light_valid'][key]:
        return 0., 0.
    point = data['pnt'][index].tolist()
    source = data['light_xpos'][key].tolist()
    delta = [coord - origin for coord, origin in zip(point, source, strict=True)]
    distance = math.hypot(*delta)
    local = [math.sumprod(delta, axis) for axis in data['light_xmat'][key].T.tolist()]
    table = data['profile'][lamp]
    height, width = table.shape
    row = math.acos(local[2] / math.hypot(*local)) * (height - 1) / math.pi
    column = (math.atan2(local[1], local[0]) % math.tau) * width / math.tau
    intensity = 0.
    for line in (math.floor(row), math.floor(row) + 1):
        for slot in (math.floor(column), math.floor(column) + 1):
            weight = (1 - abs(row - line)) * (1 - abs(column - slot))
            intensity += weight * float(table[min(line, height - 1), slot % width])
    normal = data['normal'][index].tolist()
    incidence = max(0., -math.sumprod(delta, normal)) / math.hypot(*normal)
    return intensity, intensity * incidence / distance**3


@pytest.mark.parametrize('grid', [(1, 1), (1, 7), (5, 1), (4, 9)])
def test_constant(dtype, grid):
    data = scene(dtype, (1, 5), grid=grid)
    data['profile'].fill(20)
    data['pnt'][0] = [[1, 0, 0], [2, 0, 0], [3, 4, 0], [-1, 0, 0], [0, 0, 0]]
    result = shade(**data)
    np.testing.assert_array_equal(result.intensity[..., 0], [[20, 20, 20, 20, 0]])
    check(result.irradiance, [[20, 5, 0.48, 0, 0]], dtype)
    check(result.per_light[..., 0], result.irradiance, dtype)


def test_asymmetric_axes(dtype):
    data = scene(dtype, (1, 6))
    data['pnt'][0] = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    data['normal'] = -data['pnt']
    data['profile'][0] = [[3, 9, 7, 6], [2, 4, 8, 16], [5, 1, 2, 3]]
    result = shade(**data)
    np.testing.assert_array_equal(result.irradiance, [[2, 4, 8, 16, 3, 5]])
    data['light_xmat'][0, 0] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    np.testing.assert_array_equal(shade(**data).irradiance, [[3, 2, 5, 8, 4, 16]])


def test_rotated_poles(dtype):
    data = scene(dtype, (1, 2))
    data['light_xmat'][0, 0] = [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]
    data['pnt'][0] = [[3, 0, 4], [-3, 0, -4]]
    data['normal'] = -data['pnt']
    data['profile'][0, :, 0] = [5, 3, 10]
    result = shade(**data)
    np.testing.assert_array_equal(result.intensity[..., 0], [[5, 10]])
    check(result.irradiance, [[0.2, 0.4]], dtype)


@pytest.mark.parametrize('turn', [1 / 8, 1 / 1024])
def test_seam(dtype, turn):
    data = scene(dtype, (1, 3), grid=(1, 4))
    data['profile'][0, 0] = [2, 4, 1, 8]
    angle = math.tau * turn
    data['pnt'][0, :, 1] = [-math.tan(angle), 0, math.tan(angle)]
    check(shade(**data).intensity[..., 0], [[2 + 24 * turn, 2, 2 + 8 * turn]], dtype)


@pytest.mark.parametrize('envs,grid', [(1, (4, 7)), (7, (1, 5)), (7, (5, 1)), (129, (5, 8))])
def test_scalar_batch(dtype, envs, grid):
    rng = np.random.default_rng(551)
    data = scene(dtype, (envs, 2, 3), 3, grid)
    for name in ('pnt', 'normal', 'light_xpos'):
        data[name][:] = rng.normal(size=data[name].shape)
    data['profile'][:] = rng.uniform(0.1, 1.5, data['profile'].shape)
    data['light_xmat'][:] = np.linalg.qr(rng.normal(size=data['light_xmat'].shape))[0]
    data['valid'][:, 0, 1] = False
    data['light_valid'][1::3, 1] = False
    expected = np.empty((*data['valid'].shape, 3, 2))
    for index in np.ndindex(data['valid'].shape):
        for lamp in range(3):
            expected[(*index, lamp)] = scalar(data, index, lamp)
    result = shade(**data)
    check(result.intensity, expected[..., 0], dtype)
    check(result.per_light, expected[..., 1], dtype)
    check(result.irradiance, expected[..., 1].sum(axis=-1), dtype)


def test_invalid_isolation(dtype):
    data = scene(dtype, (1, 4), 6)
    data['light_valid'][0, 0] = False
    data['light_xpos'][0, 1] = np.inf
    data['light_xmat'][0, 2] = 0
    data['light_xmat'][0, 3] = np.nan
    data['profile'][4] = np.nan
    data['normal'][0, 1] = 0
    data['pnt'][0, 2] = np.nan
    data['valid'][0, 3] = False
    with np.errstate(all='raise'):
        result = shade(**data)
    np.testing.assert_array_equal(result.intensity[..., :-1], 0)
    np.testing.assert_array_equal(result.per_light[..., :-1], 0)
    np.testing.assert_array_equal(result.irradiance, [[1, 0, 0, 0]])


def test_no_lights(dtype):
    result = shade(**scene(dtype, (7, 2), 0))
    assert result.per_light.shape == result.intensity.shape == (7, 2, 0)
    check(result.irradiance, np.zeros((7, 2)), dtype)


def test_multiple_lights(dtype):
    data = scene(dtype, count=3)
    data['profile'][:, :, :] = np.array([2, 12, 32])[:, None, None]
    data['light_xpos'][0, :, 0] = [0, -1, -3]
    data['light_valid'] = True
    result = shade(**data)
    np.testing.assert_array_equal(result.per_light, [[2, 3, 2]])
    np.testing.assert_array_equal(result.irradiance, [7])
    data['light_valid'] = [True, False, True]
    np.testing.assert_array_equal(shade(**data).irradiance, [4])
