"""Independent polynomial moments for two-sided cloth radiation.

Compare the kernel on both simulators, replaying one physical BIR across frames.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.cloth.thermal.cloth_radiative_heat.reference import cloth_radiative_heat
from neuron_sim.cloth.thermal.cloth_radiative_heat.reference import cloth_radiative_heat as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

FACES = np.array([[0, 1, 2], [2, 1, 3]])
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def triangle(dtype):
    return dict(position=np.array([[[0, 0, 0], [3, 0, 0], [0, 2, 0]]], dtype=dtype),
                faces=np.array([[0, 1, 2]]), temperature=np.full((1, 3), 300, dtype=dtype),
                emissivity=[0.8, 0.3], radiation_temperature=[500, 240], heat_capacity=20, dt=0.1)


def check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio, initial=0) <= 1


def reference(position, faces, temperature, emissivity, radiation_temperature, heat_capacity, dt, fixed=False):
    """Expand T^4; integral of barycentric powers (i,j,k) is 2A i!j!k!/(i+j+k+2)!.

    Including N_corner and the multinomial coefficient leaves A*(power+1)/105.
    Store incoming and outgoing magnitudes separately for cancellation bounds.
    """
    def rounded(value):
        return np.asarray(value, dtype=position.dtype).astype(np.float64)

    size = (len(position), len(faces))
    ambient = np.broadcast_to(rounded(radiation_temperature), (*size, 2))
    absorption = np.broadcast_to(rounded(emissivity), (*size, 2))
    old = rounded(temperature)
    capacity = np.broadcast_to(rounded(heat_capacity), old.shape)
    held = fixed | (capacity == 0)
    area = np.zeros(size)
    terms = np.zeros((*size, 3, 2, 2))
    shares = np.zeros((*old.shape, 2))
    for env, vertices in enumerate(rounded(position)):
        for face, indices in enumerate(faces):
            origin, end, tip = vertices[indices]
            edges = np.array([end - origin, tip - origin])
            area[env, face] = np.sqrt(np.linalg.det(edges @ edges.T)) / 2
            factor = area[env, face] * 5.670374419e-8 * absorption[env, face]
            values = old[env, indices]
            moments = np.zeros(3)
            for first in range(5):
                for second in range(5 - first):
                    powers = np.array([first, second, 4 - first - second])
                    moments += (powers + 1) * np.prod(values**powers) / 105
            terms[env, face, :, :, 0] = factor * ambient[env, face]**4 / 3
            terms[env, face, :, :, 1] = -factor * moments[:, None]
            for corner, vertex in enumerate(indices):
                shares[env, vertex] += rounded(dt) * terms[env, face, corner].sum(axis=0)
    side = terms.sum(axis=2)
    corner = terms.sum(axis=3)
    heat = shares.sum(axis=-1)
    updated = old + np.where(held, 0, heat / np.where(held, 1, capacity))
    return area, side, corner, shares, held, updated, rounded(dt)


def verify(data):
    result = cloth_radiative_heat(**data)
    area, side, corner, shares, held, updated, step = reference(**data)
    for field in result[1:]:
        assert field.dtype == data['position'].dtype
    np.testing.assert_array_equal(result.valid, area > 0)
    check(result.area, area)
    for actual, terms in [(result.side_power, side), (result.corner_power, corner),
                          (result.node_heat, shares), (result.external_heat, -step * side),
                          (result.boundary_heat, np.where(held[..., None], shares, 0))]:
        assert actual.shape == terms.shape[:-1]
        check(actual, terms.sum(axis=-1), np.abs(terms).sum(axis=-1))
    check(result.temperature, updated)
    np.testing.assert_array_equal(result.temperature[held], data['temperature'][held])
    np.testing.assert_array_equal(result.boundary_heat[~held], 0)
    external = result.external_heat.sum(axis=(1, 2))
    scale = np.abs(shares).sum(axis=(1, 2)) + step * np.abs(side).sum(axis=(1, 2, 3))
    check(result.node_heat.sum(axis=1) + external, 0, scale)
    capacity = np.asarray(data['heat_capacity'], dtype=result.temperature.dtype)
    stored = capacity * (result.temperature - data['temperature'])
    storage_scale = np.where(held, 0, capacity * (updated + data['temperature']))
    residual = stored.sum(axis=1) + result.boundary_heat.sum(axis=1) + external
    check(residual, 0, storage_scale.sum(axis=1) + scale)
    return result


@pytest.mark.parametrize('kelvin', [0, 313.25])
def test_reference_equilibrium(dtype, kelvin):
    data = triangle(dtype)
    data['temperature'].fill(kelvin)
    data['radiation_temperature'] = kelvin
    result = verify(data)
    for field in result[2:-1]:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.temperature, data['temperature'])


@pytest.mark.parametrize('emissivity,ambient', [([1, 0], [400, 800]), ([0, 0.6], [100, 500]), ([0.2, 1], [0, 220])])
def test_uniform_exchange(dtype, emissivity, ambient):
    result = verify(dict(triangle(dtype), emissivity=emissivity, radiation_temperature=ambient))
    np.testing.assert_array_equal(np.sign(result.side_power[0, 0]), np.sign((np.array(ambient) - 300) * emissivity))
    assert np.all(result.temperature < 300) if max(ambient) < 300 else np.all(result.temperature > 300)


def test_current_area(dtype):
    data = triangle(dtype)
    original = verify(data)
    data['position'][0, 1] *= 4
    stretched = verify(data)
    np.testing.assert_array_equal(stretched.side_power, original.side_power * 4)
    np.testing.assert_array_equal(stretched.node_heat, original.node_heat * 4)


def test_winding_and_side_assignment(dtype):
    data = triangle(dtype)
    data['temperature'][0] = [215, 340, 404]
    original = verify(data)
    flipped = dict(data, faces=data['faces'][:, ::-1], emissivity=data['emissivity'][::-1],
                   radiation_temperature=data['radiation_temperature'][::-1])
    result = verify(flipped)
    check(result.side_power, original.side_power[..., ::-1])
    check(result.node_heat, original.node_heat)
    wrong = cloth_radiative_heat(**dict(flipped, radiation_temperature=data['radiation_temperature']))
    with pytest.raises(AssertionError):
        check(wrong.node_heat, original.node_heat)


@pytest.mark.parametrize('count', [1, 129])
def test_shared_edge(dtype, count):
    rng = np.random.default_rng(2701)
    vertices = [[0, 0, 0], [1, 0, 1], [0, 2, 0], [2, 2, -1], [4, 1, 1]]
    data = dict(position=(vertices + rng.uniform(-0.2, 0.2, (count, 5, 3))).astype(dtype),
                faces=np.array([[0, 1, 2], [2, 1, 3]]),
                temperature=rng.uniform(190, 470, (count, 5)).astype(dtype),
                emissivity=rng.uniform(0.1, 1, (count, 2, 2)),
                radiation_temperature=rng.uniform(100, 610, (count, 2, 2)),
                heat_capacity=[30, 0, 13.2, 40, 1], fixed=[False, False, True, False, False], dt=0.017)
    result = verify(data)
    np.testing.assert_array_equal(result.temperature[:, 4], data['temperature'][:, 4])
    np.testing.assert_array_equal(result.node_heat[:, 4], 0)


def test_invalid_faces(dtype):
    data = triangle(dtype)
    data['position'] = np.concatenate((data['position'], np.array([[[6, 0, 0]]], dtype=dtype)), axis=1)
    data['temperature'] = np.full((1, 4), 300, dtype=dtype)
    data['faces'] = np.array([[0, 1, 2], [0, 0, 2], [0, 1, 3]])
    result = verify(data)
    for field in (result.area, result.side_power, result.corner_power, result.external_heat):
        np.testing.assert_array_equal(field[:, 1:], 0)


def test_zero_step(dtype):
    data = dict(triangle(dtype), dt=0)
    result = verify(data)
    assert np.any(result.side_power)
    np.testing.assert_array_equal(result.temperature, data['temperature'])
    np.testing.assert_array_equal(result.node_heat, 0)


def test_negative_absolute_temperature(dtype):
    data = triangle(dtype)
    data['temperature'][0, 1] = -1
    with pytest.raises(ValueError):
        cloth_radiative_heat(**data)


@pytest.mark.parametrize('change', [dict(dt=-1), dict(heat_capacity=-1), dict(emissivity=1.1),
                                    dict(radiation_temperature=-1), dict(radiation_temperature=np.nan),
                                    dict(dt=100, radiation_temperature=0)])
def test_invalid_thermal_state(dtype, change):
    with pytest.raises(ValueError):
        cloth_radiative_heat(**dict(triangle(dtype), **change))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.cloth.thermal.cloth_radiative_heat import kernel as device
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    program = device.build(faces=FACES, vertices=5)
    if request.param == 'nki':
        def simulate(**data):
            with simulator_only():
                return device.cloth_radiative_heat(**data)

        return simulate

    folder = tmp_path_factory.mktemp('radiation')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    initial = tuple(np.ones(shape, np.float32) for shape in program.shapes)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA'] == 15
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(self, *args):
        assert self is program
        for name, value in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=30)
        result = tuple(np.load(path) for path in outputs)
        assert np.isin(result[0], [0, 1]).all()
        return result

    for actual, expected in zip(replay(program, *initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)

    def compiled(**data):
        assert_array_equal(data['faces'], FACES)
        assert data['temperature'].shape[1] == 5
        with patch.object(device, 'build', return_value=program), patch.object(Kernel, 'simulate_batch', replay):
            return device.cloth_radiative_heat(**data)

    return compiled


def _scene(count):
    rng = np.random.default_rng(127)
    vertices = [[0, 0, 0], [1, 0, 1], [0, 2, 0], [2, 2, -1], [4, 1, 1]]
    return dict(position=(vertices + rng.uniform(-0.2, 0.2, (count, 5, 3))).astype(np.float32), faces=FACES,
                temperature=rng.uniform(190, 470, (count, 5)).astype(np.float32),
                emissivity=rng.uniform(0.1, 1, (count, 2, 2)).astype(np.float32),
                radiation_temperature=rng.uniform(100, 610, (count, 2, 2)).astype(np.float32),
                heat_capacity=[30, 0, 13.2, 40, 1], fixed=[False, False, True, False, False], dt=0.017)


def _check(actual, data):
    expected = numpy_ref(**data)
    _, side, corner, shares, held, _, step = reference(**data)
    terms = dict(side_power=side, corner_power=corner, node_heat=shares, external_heat=-step * side,
                 boundary_heat=np.where(held[..., None], shares, 0))
    assert_array_equal(actual.valid, expected.valid, strict=True)
    for name in expected._fields[1:]:
        value = getattr(actual, name)
        target = getattr(expected, name).astype(np.float64)
        assert value.shape == target.shape and value.dtype == np.float32
        scale = np.abs(terms[name]).sum(axis=-1) if name in terms else np.abs(target)
        ratio = np.abs(value - target) / (LIMIT * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max())
    assert_array_equal(actual.temperature[held], data['temperature'][held])
    assert_array_equal(actual.boundary_heat[~held], 0)
    assert_array_equal(actual.temperature[:, 4], data['temperature'][:, 4])
    assert_array_equal(actual.node_heat[:, 4], 0)
    for field in (actual.area, actual.side_power, actual.corner_power, actual.external_heat):
        assert_array_equal(field[~expected.valid], 0)
    capacity = np.broadcast_to(np.asarray(data['heat_capacity'], np.float32), held.shape)
    stored = capacity * (actual.temperature.astype(np.float64) - data['temperature'])
    balance = (stored + actual.boundary_heat).sum(axis=1) + actual.external_heat.sum(axis=(1, 2), dtype=np.float64)
    storage_scale = np.where(held, 0, capacity * (expected.temperature + data['temperature']))
    scale = storage_scale.sum(axis=1) + np.abs(shares).sum(axis=(1, 2)) + step * np.abs(side).sum(axis=(1, 2, 3))
    assert (np.abs(balance) <= LIMIT * (1 + scale)).all()
    return expected


@pytest.mark.parametrize('kelvin', [0, 313.25])
def test_kernel_equilibrium(run, kelvin):
    data = _scene(1)
    data['temperature'].fill(kelvin)
    data['radiation_temperature'] = kelvin
    actual = run(**data)
    _check(actual, data)
    for field in actual[2:-1]:
        assert_array_equal(field, 0)
    assert_array_equal(actual.temperature, data['temperature'])


def test_scale_and_zero_step(run):
    data = dict(_scene(7), dt=0.)
    before = run(**data)
    _check(before, data)
    data['position'] *= 2
    after = run(**data)
    _check(after, data)
    assert_array_equal(after.area, 4 * before.area)
    assert_array_equal(after.side_power, 4 * before.side_power)
    assert_array_equal(after.temperature, data['temperature'])
    assert_array_equal(after.node_heat, 0)


def test_sides(run):
    data = dict(_scene(7), emissivity=[0.9, 0.25], radiation_temperature=[550, 100])
    actual = run(**data)
    _check(actual, data)
    assert (actual.side_power[..., 0] > 0).all() and (actual.side_power[..., 1] < 0).all()
    wrong = run(**dict(data, radiation_temperature=[100, 550]))
    with pytest.raises(AssertionError, match='side_power'):
        _check(wrong, data)
    swapped = dict(data, emissivity=[0.25, 0.9], radiation_temperature=[100, 550])
    flipped = run(**swapped)
    _check(flipped, swapped)
    assert_array_equal(flipped.side_power, actual.side_power[..., ::-1])
    assert_array_equal(flipped.node_heat, actual.node_heat)


def test_collinear_and_insulated(run):
    data = _scene(7)
    data['position'][:3, :4] = [[0, 0, 0], [1, 2, 3], [2, 4, 6], [3, 6, 9]]
    data['emissivity'][3:] = 0
    actual = run(**data)
    _check(actual, data)
    assert not actual.valid[:3].any() and actual.valid[3:].all()
    for field in actual[2:-1]:
        assert_array_equal(field, 0)
    assert_array_equal(actual.temperature, data['temperature'])


def test_reject_below_absolute_zero(run):
    data = dict(_scene(1), dt=100., radiation_temperature=0., heat_capacity=1., fixed=False)
    for advance in (numpy_ref, run):
        with pytest.raises(ValueError, match='invalid absolute temperature'):
            advance(**data)


@pytest.mark.parametrize('count', [1, 129])
def test_dynamic_frames(run, count):
    data = _scene(count)
    original = data['position'].copy()
    reference_temperature = data['temperature']
    for frame in range(3):
        if frame == 1:
            data['position'][::2, 0] = original[::2, 1]
            data['position'][1::2, 3] = original[1::2, 2]
            data.update(fixed=[True, False, False, False, False], heat_capacity=[15, 10, 30, 0, 20],
                        emissivity=[0., 1.], radiation_temperature=[400, 140], dt=0.024)
        if frame == 2:
            data.update(position=original, fixed=False, heat_capacity=20, emissivity=[0.7, 0.],
                        radiation_temperature=[570, 180], dt=0.01)
        actual = run(**data)
        expected = _check(actual, data)
        independent = numpy_ref(**dict(data, temperature=reference_temperature))
        reference_temperature = independent.temperature
        assert_array_equal(actual.valid.sum(axis=1), 1 if frame == 1 else 2)
        assert np.any(expected.temperature != data['temperature'])
        error = np.abs(actual.temperature.astype(np.float64) - reference_temperature)
        ratio = error / (LIMIT * (1 + np.abs(reference_temperature.astype(np.float64))))
        assert ratio.max() <= 1
        data['temperature'] = actual.temperature
