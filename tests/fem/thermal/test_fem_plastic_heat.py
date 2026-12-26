"""Analytic paths and independent energy balances for tetrahedral heating.

Float32 plastic heat checks on NKI and the compiled trn2 program.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_plasticity.reference import fem_plasticity
from neuron_sim.fem.thermal.fem_plastic_heat.reference import fem_plastic_heat
from neuron_sim.fem.thermal.fem_plastic_heat.reference import fem_plastic_heat as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def mesh(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6], [1, 1, 0]], dtype)
    return reference, np.array([[0, 1, 2, 3], [4, 2, 1, 0]])


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.all(ratio <= 1), ratio.max()


def test_uniaxial_cycle(mesh, dtype):
    """E=12, nu=0. Each segment is wholly elastic or wholly plastic."""
    reference, tets = mesh
    plastic = np.zeros((1, 1, 3, 3), dtype)
    history = np.zeros((1, 1), dtype)
    temperature = np.full((1, 6), 10, dtype)
    materials = tuple(np.array([value], dtype) for value in (4, 6, 1.5, 6))
    previous_stress = previous_extension = total_heat = 0.0
    for stress, permanent in [(0.75, 0), (1.5, 0), (1.875, 1 / 16), (2.25, 1 / 8),
                              (0.75, 1 / 8), (-2.25, 1 / 8), (-2.625, 1 / 16)]:
        extension = permanent + stress / 12
        strain = np.array([extension, -permanent / 2, -permanent / 2], dtype)
        step = fem_plasticity(reference, tets[:1], (reference * strain)[None], *materials, plastic, history)
        result = fem_plastic_heat(reference, tets[:1], history, step.equivalent_plastic_strain,
                                  *materials[2:], 0.75, 2, temperature)
        external = (stress + previous_stress) * (extension - previous_extension) / 2
        elastic = (stress**2 - previous_stress**2) / 24
        work = external - elastic
        check(result.plastic_work, [[work]], dtype)
        check(result.element_heat, [[0.75 * work]], dtype)
        check(result.unconverted_work, [[0.25 * work]], dtype)
        total_heat += 0.75 * work
        check(result.temperature, [[10 + total_heat / 2] * 4 + [10, 10]], dtype)
        if work == 0:
            np.testing.assert_array_equal(result.plastic_work, 0)
            np.testing.assert_array_equal(result.temperature, temperature)
        previous_stress, previous_extension = stress, extension
        plastic, history, temperature = step.plastic_strain, step.equivalent_plastic_strain, result.temperature


@pytest.mark.parametrize('valid', [True, False])
def test_no_flow(mesh, dtype, valid):
    reference, tets = mesh
    history = np.zeros((1, 2), dtype)
    temperature = np.array([[-0., 1, 2, 3, 4, 5]], dtype)
    current = history if valid else history + 1
    result = fem_plastic_heat(reference, tets, history, current, 2, 3, 1, 4, temperature, valid=valid)
    np.testing.assert_array_equal(result.nodal_capacity, np.array([[3, 3, 3, 1, 2, 0]]) * valid)
    for field in (result.plastic_work, result.element_heat, result.unconverted_work, result.nodal_heat,
                  result.fixed_heat, result.temperature_increment):
        np.testing.assert_array_equal(field, 0)
    assert result.temperature.tobytes() == temperature.tobytes()


@pytest.mark.parametrize('fraction', [0, 0.375, 1])
def test_perfect_plasticity(mesh, dtype, fraction):
    reference, tets = mesh
    old = np.array([[0.5]], dtype)
    temperature = np.zeros((1, 6), dtype)
    result = fem_plastic_heat(reference, tets[1:], old, old + 0.25, 8, 0, fraction, 4, temperature)
    check(result.plastic_work, [[4]], dtype)
    check(result.element_heat, [[4 * fraction]], dtype)
    check(result.unconverted_work, [[4 * (1 - fraction)]], dtype)
    check(result.temperature_increment, [[fraction / 2] * 3 + [0, fraction / 2, 0]], dtype)
    np.testing.assert_array_equal(temperature, 0)
    if not fraction:
        np.testing.assert_array_equal(result.temperature, temperature)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(mesh, dtype, count):
    reference, tets = mesh
    rng = np.random.default_rng(47)
    old, delta, strength, slope, fraction, capacity = rng.uniform(0.1, 1, (6, count, 2)).astype(dtype)
    new = old + delta
    new[::3, 1] = old[::3, 1]
    valid = np.ones((count, 2), bool)
    valid[1::4, 0] = False
    fixed = rng.random((count, 6)) < 0.3
    initial = rng.uniform(1, 30, (count, 6)).astype(dtype)
    for field in (old, new, strength, slope, fraction, capacity, initial, valid, fixed):
        field.flags.writeable = False
    result = fem_plastic_heat(reference, tets, old, new, strength, slope, fraction, capacity, initial,
                              valid=valid, fixed=fixed)
    before, after, yield0, modulus, beta, storage, start = (
        field.astype(np.float64) for field in (old, new, strength, slope, fraction, capacity, initial)
    )
    volumes = valid * np.array([1., 2.])
    work = volumes * (yield0 * (after - before) + modulus * (after**2 - before**2) / 2)
    heat = beta * work
    weights = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 1, 0]]) / 4
    nodal = heat @ weights
    lumped = (storage * volumes) @ weights
    reaction = np.where(fixed, -nodal, 0)
    rise = np.divide(nodal + reaction, lumped, where=lumped > 0, out=np.zeros_like(start))
    targets = (work, heat, work * (1 - beta), lumped, nodal, reaction, rise, start + rise)
    for actual, expected in zip(result[1:], targets, strict=True):
        check(actual, expected, dtype)
        np.testing.assert_array_equal(actual[expected == 0], 0)
    np.testing.assert_array_equal(result.temperature[rise == 0], initial[rise == 0])
    stored = (result.nodal_capacity * result.temperature_increment).sum(axis=1)
    accounted = stored - result.fixed_heat.sum(axis=1) + result.unconverted_work.sum(axis=1)
    check(accounted, work.sum(axis=1), dtype)


def test_thermostat(mesh, dtype):
    reference, tets = mesh
    old = np.zeros((1, 2), dtype)
    temperature = np.arange(6, dtype=dtype)[None]
    result = fem_plastic_heat(reference, tets, old, old + 1, [4, 8], 0, [1, 0.5], 1, temperature, fixed=True)
    check(result.fixed_heat, [[-3, -3, -3, -1, -2, 0]], dtype)
    np.testing.assert_array_equal(result.temperature, temperature)
    np.testing.assert_array_equal(result.temperature_increment, 0)


def test_degenerate_and_frozen(mesh, dtype):
    reference, tets = mesh
    mixed = np.vstack((tets, [0, 1, 2, 5], [1, 2, 3, 1]))
    old = np.array([[0, np.nan, np.nan, np.nan]], dtype)
    result = fem_plastic_heat(reference, mixed, old, old + 1, 4, 0, 1, [2, 0, 0, 0],
                              np.zeros((1, 6), dtype), valid=[True, False, True, True])
    np.testing.assert_array_equal(result.invalid_tets, [False, False, True, True])
    np.testing.assert_array_equal(result.plastic_work, [[4, 0, 0, 0]])
    np.testing.assert_array_equal(result.nodal_capacity, [[0.5] * 4 + [0, 0]])
    np.testing.assert_array_equal(result.temperature, [[2] * 4 + [0, 0]])


@pytest.mark.parametrize(('new', 'fraction', 'capacity'), [(0, 1, 2), (2, -0.1, 1), (2, 1.1, 1), (2, 1, 0),
                                                           (np.nan, 1, 2)])
def test_invalid_inputs(mesh, dtype, new, fraction, capacity):
    reference, tets = mesh
    history = np.ones((1, 2), dtype)
    with pytest.raises(ValueError):
        fem_plastic_heat(reference, tets, history, history * new, 4, 0, fraction, capacity, np.zeros((1, 6), dtype))


REFERENCE = np.array([
    [0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6], [1, 1, 0], [4, 5, 6],
], np.float32)
TETS = np.array([[3, 2, 0, 1], [0, 1, 4, 2], [0, 1, 2, 5], [1, 3, 3, 4]])
CASES = [('unload', 1), ('yield', 7), ('shared', 5), ('fixed', 9), ('masked', 129), ('frames', 7)]


def _check(actual, expected, temperature):
    np.testing.assert_array_equal(actual.invalid_tets, expected.invalid_tets, strict=True)
    peak = (0., '', 0)
    for name in expected._fields[1:]:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        assert np.isfinite(result).all() and np.isfinite(reference).all()
        silent = reference == 0
        if name == 'temperature':
            silent |= expected.temperature_increment == 0
            np.testing.assert_array_equal(result[silent].view(np.uint32), temperature[silent].view(np.uint32))
        np.testing.assert_array_equal(result[silent].view(np.uint32), reference[silent].view(np.uint32))
        scale = np.abs(reference.astype(np.float64))
        if name == 'unconverted_work':
            scale = expected.plastic_work.astype(np.float64) + expected.element_heat
        ratio = np.abs(result.astype(np.float64) - reference) / ((scale + 1) * 16 * np.finfo(np.float32).eps)
        location = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, location, ratio.max())
        peak = max(peak, (float(ratio.max()), name, int(location[0])))


def _exercise(case, count, monkeypatch, folder=None):
    from neuron_sim.fem.thermal.fem_plastic_heat import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    tets = TETS[:1] if case in ('unload', 'yield') else TETS
    rng = np.random.default_rng(147)
    shape = count, len(tets)
    old = rng.random(shape, dtype=np.float32)
    temperature = 280 + 30 * rng.random((count, len(REFERENCE)), dtype=np.float32)
    expected_temperature = temperature.copy()
    fixed = np.zeros_like(temperature, bool)
    valid = np.ones(shape, bool)
    if case in ('fixed', 'masked', 'frames'):
        fixed[::2, 0] = True
        fixed[1::2, 3:5] = True
    if case == 'masked':
        valid[::3, 0] = False
        valid[::5, 1] = False
    inactive = ~valid
    inactive[:, 2:] = True
    old[inactive] = np.nan
    kernel = fem.build(REFERENCE, tets, G=2 if case == 'shared' else 1)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    launches = []
    if folder is not None:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compiler = compiled_support.namespace()

        def compiled(*args):
            path = folder / str(len(launches))
            path.mkdir()
            neff, outputs = compiler['compile_trn2'](
                kernel.function, *args, artifacts_dir=str(path), simulate_compiled=True,
            )
            assert Path(neff).stat().st_size > 0
            counts = compiler['instruction_counts'](path)
            assert counts['TENSOR_TENSOR'] > 0
            for index, output in enumerate(outputs):
                rows = len(tets) if index < 3 else len(REFERENCE)
                assert output.shape == (128, kernel.G, rows, 1) and output.dtype == np.float32
            launches.append(neff)
            return outputs

        monkeypatch.setattr(kernel, 'simulate_batch', compiled)

    frames = 3 if case == 'frames' else 1
    for frame in range(frames):
        change = rng.random(shape, dtype=np.float32)
        if case == 'unload' or frame == 1:
            change.fill(0)
        if case == 'shared':
            change[::2, 1] = 0
        new = old + change
        strength = 10 + 90 * rng.random(shape, dtype=np.float32)
        slope = 25 * rng.random(shape, dtype=np.float32)
        fraction = rng.random(shape, dtype=np.float32)
        capacity = 1 + 7 * rng.random(shape, dtype=np.float32)
        if case == 'yield':
            fraction[:2, 0] = (0, 1)
        strength[inactive], slope[inactive] = np.inf, -np.inf
        fraction[inactive], capacity[inactive] = np.nan, np.nan
        args = old, new, strength, slope, fraction, capacity
        expected = numpy_ref(REFERENCE, tets, *args, temperature, valid=valid, fixed=fixed)
        if folder is None:
            with simulator_only():
                actual = kernel.run(*args, temperature, valid=valid, fixed=fixed)
        else:
            actual = kernel.run(*args, temperature, valid=valid, fixed=fixed)
        _check(actual, expected, temperature)
        if frames > 1:
            trajectory = numpy_ref(REFERENCE, tets, *args, expected_temperature, valid=valid, fixed=fixed)
            expected_temperature = trajectory.temperature
            reference = expected_temperature.astype(np.float64)
            drift = np.abs(actual.temperature - reference) / ((1 + np.abs(reference)) * 16 * np.finfo(np.float32).eps)
            assert drift.max() <= 1
        old, temperature = new, actual.temperature
    if folder is not None:
        assert len(launches) == frames * ((count + 128 * kernel.G - 1) // (128 * kernel.G))


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', CASES)
def test_nki(case, count, monkeypatch):
    _exercise(case, count, monkeypatch)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count', CASES)
def test_trn2(case, count, monkeypatch, tmp_path):
    _exercise(case, count, monkeypatch, tmp_path)
