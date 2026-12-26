"""Analytic equilibria and a particle-by-particle thermal force balance.

The kernel cases run the same runtime material and state changes on both backends.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.transport.sph_thermal_buoyancy.reference import sph_thermal_buoyancy
from neuron_sim.sph.transport.sph_thermal_buoyancy.reference import sph_thermal_buoyancy as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def case(request):
    dtype = request.param
    pos = np.arange(12, dtype=dtype).reshape(1, 4, 3)
    return dict(pos=pos, vel=np.zeros_like(pos), mass=np.array([[1, 3, 2, 4]], dtype),
                valid=np.ones((1, 4), bool), temperature=np.array([[24, 24, 16, 16]], dtype),
                reference_temperature=20, reference_density=1024, thermal_expansion=1/64,
                gravity=np.array([0, 0, -8], dtype), acceleration=np.zeros_like(pos), dt=.25)


@pytest.mark.parametrize('neutral', ['reference', 'zero_expansion', 'zero_gravity'])
def test_background_only(case, neutral):
    if neutral == 'reference':
        case['temperature'].fill(20)
    elif neutral == 'zero_expansion':
        case['thermal_expansion'] = 0
    else:
        case['gravity'].fill(0)
    case['vel'][:] = [1, -2, 3]
    case['acceleration'][:] = [2, 0, -1]
    result = sph_thermal_buoyancy(**case)
    expected_vel = case['vel'] + .25 * case['acceleration']
    np.testing.assert_array_equal(result['density_delta'], [[-64, -64, 64, 64]] if neutral == 'zero_gravity' else 0)
    np.testing.assert_array_equal(result['buoyancy_acc'], 0)
    np.testing.assert_array_equal(result['buoyancy_force'], 0)
    np.testing.assert_array_equal(result['acceleration'], case['acceleration'])
    np.testing.assert_array_equal(result['vel'], expected_vel)
    np.testing.assert_array_equal(result['pos'], case['pos'] + .25 * expected_vel)


@pytest.mark.parametrize('gravity', [[0, 0, -8], [8, 0, 0], [4, -4, 8]])
def test_hot_cold_groups(case, gravity):
    case['gravity'][:] = gravity
    result = sph_thermal_buoyancy(**case)
    direction = np.array(gravity) / 16
    expected = np.array([[[-1], [-1], [1], [1]]]) * direction
    np.testing.assert_array_equal(result['density_delta'], [[-64, -64, 64, 64]])
    np.testing.assert_array_equal(result['buoyancy_acc'], expected)
    np.testing.assert_array_equal(result['buoyancy_force'], expected * case['mass'][..., None])
    np.testing.assert_array_equal(result['buoyancy_force'].sum(axis=(0, 1)), 2 * direction)
    np.testing.assert_array_equal(result['acceleration'], expected)
    np.testing.assert_array_equal(result['vel'], expected / 4)
    np.testing.assert_array_equal(result['pos'], case['pos'] + expected / 16)


def test_material_references(case):
    case.update(reference_temperature=[20, 24, 20, 12], reference_density=[512, 900, 1024, 256],
                thermal_expansion=[1/64, 1/32, 1/128, 1/32])
    case['temperature'].fill(20)
    result = sph_thermal_buoyancy(**case)
    np.testing.assert_array_equal(result['density_delta'], [[0, 112.5, 0, -64]])
    np.testing.assert_array_equal(result['buoyancy_acc'][..., 2], [[0, -1, 0, 2]])
    np.testing.assert_array_equal(result['buoyancy_force'][..., 2], [[0, -3, 0, 8]])


def test_no_duplicate_gravity(case):
    case['acceleration'][:] = case['gravity']
    result = sph_thermal_buoyancy(**case)
    np.testing.assert_array_equal(result['acceleration'][..., 2], [[-7.5, -7.5, -8.5, -8.5]])
    np.testing.assert_array_equal(result['vel'][..., 2], [[-1.875, -1.875, -2.125, -2.125]])


def test_zero_step(case):
    case['dt'] = 0
    case['vel'].fill(1)
    result = sph_thermal_buoyancy(**case)
    np.testing.assert_array_equal(result['pos'], case['pos'])
    np.testing.assert_array_equal(result['vel'], case['vel'])
    np.testing.assert_array_equal(result['acceleration'][..., 2], [[.5, .5, -.5, -.5]])


@pytest.mark.parametrize('field, values', [('mass', [0, np.inf]), ('temperature', [np.nan, np.inf]),
                                          ('reference_density', [-1, np.nan]), ('thermal_expansion', [np.inf, np.nan])])
def test_isolation(case, field, values):
    case['valid'][0, 0] = False
    case['mass'][0, 0] = np.nan
    case['pos'][0, 0, 1] = np.nan
    case['vel'].fill(2)
    case['acceleration'].fill(1)
    case[field] = np.broadcast_to(case[field], (1, 4)).astype(case['pos'].dtype)
    case[field][0, 1:3] = values
    with np.errstate(all='raise'):
        result = sph_thermal_buoyancy(**case)
    np.testing.assert_array_equal(result['active'], [[False, False, False, True]])
    np.testing.assert_array_equal(result['bad_mass'], [[False, field == 'mass', field == 'mass', False]])
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(result[key][:, :3], case[key][:, :3])
    for key in ('density_delta', 'buoyancy_acc', 'buoyancy_force', 'acceleration'):
        np.testing.assert_array_equal(result[key][:, :3], 0)
    np.testing.assert_array_equal(result['vel'][0, 3], [2.25, 2.25, 2.125])


def scalar_reference(pos, vel, mass, valid, temperature, reference_temperature, reference_density,
                     thermal_expansion, gravity, acceleration, dt):
    expected = dict(pos=pos.astype(float), vel=vel.astype(float), density_delta=np.zeros(mass.shape),
                    buoyancy_force=np.zeros(pos.shape), buoyancy_acc=np.zeros(pos.shape),
                    acceleration=np.zeros(pos.shape))
    for env, particle in np.ndindex(valid.shape):
        index = env, particle
        if not valid[index]:
            continue
        weight = float(mass[index])
        density = float(reference_density[index])
        volume = weight / density
        cooling = float(reference_temperature[index]) - float(temperature[index])
        delta = density * float(thermal_expansion[index]) * cooling
        expected['density_delta'][index] = delta
        for axis in range(3):
            component = env, particle, axis
            force = (delta * volume) * float(gravity[env, axis])
            total = float(acceleration[component]) + force / weight
            expected['buoyancy_force'][component] = force
            expected['buoyancy_acc'][component] = force / weight
            expected['acceleration'][component] = total
            expected['vel'][component] += float(dt[env]) * total
            expected['pos'][component] += float(dt[env]) * expected['vel'][component]
    return expected


@pytest.mark.parametrize('nenv', [1, 129])
def test_multistep(case, nenv):
    dtype = case['pos'].dtype
    rng = np.random.default_rng(3018)
    shape = (nenv, 9)

    def sample(low, high, size=shape):
        return rng.uniform(low, high, size).astype(dtype)

    case.update(pos=sample(-2, 2, (*shape, 3)), vel=sample(-1, 1, (*shape, 3)), mass=sample(.1, 5),
                valid=rng.random(shape) > .15, reference_density=sample(700, 1200),
                reference_temperature=sample(280, 310), thermal_expansion=sample(.0001, .002),
                gravity=sample(-10, 10, (nenv, 3)), dt=sample(.001, .05, nenv))
    peak = {}
    for _ in range(6):
        case.update(temperature=sample(270, 320), acceleration=sample(-2, 2, (*shape, 3)))
        expected = scalar_reference(**case)
        result = sph_thermal_buoyancy(**case)
        np.testing.assert_array_equal(result['active'], case['valid'])
        np.testing.assert_array_equal(result['bad_mass'], False)
        for key, reference in expected.items():
            actual = result[key]
            assert actual.dtype == dtype and actual.shape == reference.shape
            np.testing.assert_array_equal(actual[~case['valid']], reference[~case['valid']])
            ratio = abs(actual - reference) / (16 * np.finfo(dtype).eps * (abs(reference) + 1))
            assert np.all(ratio <= 1), (key, ratio.max())
            peak[key] = max(peak.get(key, 0.), float(ratio.max()))
        case.update(pos=result['pos'], vel=result['vel'])


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        def simulate(kernel, args):
            with _testing.simulator_only():
                return kernel.simulate_batch(*args)
        return simulate

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        stats = compiler.instruction_counts(folder)
        assert Path(neff).stat().st_size > 0 and stats['COPY_PREDICATED'] > 0
        return outputs
    return compiled


def _case(nenv):
    rng = np.random.default_rng(130)
    shape = (nenv, 6)
    table = np.tile(np.array([[20, 1024, 1/64], [25, 800, .003], [15, 900, 0]], np.float32), (nenv, 1, 1))
    table[:, 1, 1] += np.arange(nenv) % 37
    ids = (np.arange(nenv)[:, None] + np.arange(6)) % 3
    gravity = np.tile(np.array([4, -2, -8], np.float32), (nenv, 1))
    gravity[:, 0] += np.arange(nenv) % 7
    return dict(pos=rng.uniform(-2, 2, (*shape, 3)).astype(np.float32),
                vel=rng.uniform(-1, 1, (*shape, 3)).astype(np.float32),
                mass=rng.uniform(.1, 5, shape).astype(np.float32), valid=np.ones(shape, bool),
                temperature=rng.uniform(10, 32, shape).astype(np.float32), material_id=ids.astype(np.int32),
                materials=table, gravity=gravity, acceleration=rng.uniform(-2, 2, (*shape, 3)).astype(np.float32),
                dt=rng.uniform(.001, .05, nenv).astype(np.float32))


def _reference(case):
    args = case.copy()
    ids = args.pop('material_id')
    table = args.pop('materials')
    selected = table[np.arange(len(ids))[:, None], np.where(args['valid'], ids, 0)]
    return numpy_ref(**args, reference_temperature=selected[..., 0], reference_density=selected[..., 1],
                     thermal_expansion=selected[..., 2])


def _compare(actual, expected, dt):
    assert actual.keys() == expected.keys()
    for name, reference in expected.items():
        value = actual[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference)
            continue
        fixed = ~expected['active']
        if name in ('pos', 'vel'):
            fixed = fixed | (dt[:, None] == 0)
        np.testing.assert_array_equal(value[fixed].view(np.uint32), reference[fixed].view(np.uint32))
        np.testing.assert_array_equal(value[reference == 0], 0)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(value[~finite], reference[~finite])
        scale = 16 * np.finfo(np.float32).eps * (np.abs(reference.astype(float)) + 1)
        ratio = np.zeros(reference.shape)
        ratio[finite] = np.abs(value[finite] - reference[finite].astype(float)) / scale[finite]
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, ratio[worst])


def _run(launch, kernel, case):
    from neuron_sim.sph.transport.sph_thermal_buoyancy import kernel as thermal

    data = thermal.prepare(**case)
    batches = []
    for args in kernel.batches(data):
        outputs = launch(kernel, args)
        batch = {}
        for name, output in zip(kernel.writes, outputs, strict=True):
            mask = name in ('active', 'bad_mass')
            width = 1 if mask or name == 'density_delta' else 3
            assert output.shape == (128, kernel.G, data.mass.shape[1], width)
            assert output.dtype == (np.int32 if mask else np.float32)
            if mask:
                assert np.all((output == 0) | (output == 1))
                output = output.astype(bool)
            rows = output.reshape(-1, data.mass.shape[1], width)
            batch[name] = rows[..., 0] if width == 1 else rows
        batches.append(batch)
    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    return {name: np.concatenate([batch[name] for batch in batches])[:data.nenv] for name in kernel.writes}


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('mode', ['isothermal', 'zero_response', 'gravity_once', 'isolation', 'sequence'])
def test_thermal(launch, nenv, mode):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.transport.sph_thermal_buoyancy import kernel as thermal

    case = _case(nenv)
    kernel = thermal.build(6, 3)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if mode == 'isothermal':
        case['temperature'][:] = case['materials'][np.arange(nenv)[:, None], case['material_id'], 0]
    elif mode == 'zero_response':
        case['materials'][::2, :, 2] = 0
        case['gravity'][1::2] = 0
    elif mode == 'gravity_once':
        case['acceleration'][:] = case['gravity'][:, None, :]
        case['temperature'][0, :2] = [24, 21]
    elif mode == 'isolation':
        case['mass'][:, :2] = [-1, np.inf]
        case['valid'][:, 2] = False
        case['material_id'][:, 2] = -1
        case['pos'][:, 2, 0] = np.nan
        case['temperature'][:, 3] = np.inf
        case['materials'][:, 1, 1] = -1
        case['gravity'][1::5, 2] = np.nan
        case['vel'][2::5, 5, 0] = np.inf
        case['acceleration'][3::5, 4, 1] = np.nan
        case['materials'][4::5, 2, 2] = np.nan
    else:
        case['temperature'][:, :2] = [30, 10]
        case['valid'][:, 3] = False
        case['dt'][1::7] = 0

    reference = case.copy()
    for frame in range(4 if mode == 'sequence' else 1):
        if frame == 1:
            temp0 = case['materials'][np.arange(nenv)[:, None], case['material_id'], 0]
            case['temperature'][:] = 2 * temp0 - case['temperature']
        elif frame == 2:
            case['gravity'] *= -1
        elif frame == 3:
            case['material_id'][:] = (case['material_id'] + 1) % 3
            case['materials'][:, 0, 2] *= 2
            case['valid'][:, 2:4] = [False, True]
        expected = _reference(reference)
        actual = _run(launch, kernel, case)
        _compare(actual, expected, case['dt'])
        if mode == 'gravity_once':
            np.testing.assert_array_equal(actual['acceleration'][0, 0], [3.75, -1.875, -7.5])
            for field in ('acceleration', 'material_id'):
                wrong = case.copy()
                if field == 'acceleration':
                    wrong[field] = case[field] + case['gravity'][:, None, :]
                else:
                    wrong[field] = (case[field] + 1) % 3
                with pytest.raises(AssertionError):
                    _compare(actual, _reference(wrong), case['dt'])
        for name in ('pos', 'vel'):
            case[name] = actual[name]
            reference[name] = expected[name]


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_zero_step(launch):
    from neuron_sim.sph.transport.sph_thermal_buoyancy import kernel as thermal

    case = _case(7)
    case['dt'][:] = 0
    actual = _run(launch, thermal.build(6, 3, G=2), case)
    _compare(actual, _reference(case), case['dt'])
    assert np.any(actual['buoyancy_force'] != 0)


@pytest.mark.simulator
def test_nki_array_api():
    from neuron_sim.sph.transport.sph_thermal_buoyancy import kernel as thermal
    from tests.support import kernel_contract_checks as _testing

    case = _case(129)
    for invalid in (-1, 3):
        case['material_id'][-1, -1] = invalid
        with pytest.raises(ValueError, match='material_id'):
            thermal.sph_thermal_buoyancy(**case)
    case['valid'][-1, -1] = False
    with _testing.simulator_only():
        actual = thermal.sph_thermal_buoyancy(**case)
    _compare(actual, _reference(case), case['dt'])
