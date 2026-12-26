"""Particle-by-particle snapshot reference for SPH shifting.

Compare both execution levels against independent reference snapshots.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_particle_shift.reference import sph_particle_shift
from neuron_sim.sph.core.sph_particle_shift.reference import sph_particle_shift as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def case(request):
    dtype = request.param
    pos = np.array([[[0, 0, 0], [.25, .125, 0], [-.125, .375, .25], [.5, -.125, .125]]], dtype)
    return dict(pos=pos, vel=np.array([[[1, 2, 3], [2, -1, 0], [0, 1, 4], [-2, 1, 1]]], dtype),
                mass=np.array([[.25, .5, .375, .125]], dtype), density=np.array([[2, 3, 4, 2.5]], dtype),
                smoothing_length=1.25, strength=.125, max_shift=.0625, valid=np.ones((1, 4), bool),
                fixed=np.zeros((1, 4), bool), pair=np.array([[[0, 1], [2, 0], [1, 2], [0, 3], [3, 1]]]),
                pair_valid=np.ones((1, 5), bool), surface_normal=np.zeros_like(pos))


def dot(left, right):
    return sum(first * second for first, second in zip(left, right, strict=True))


def snapshot(pos, vel, mass, density, smoothing_length, strength, max_shift,
             valid, fixed, pair, pair_valid, surface_normal):
    pos, vel, mass, density = (field.astype(float) for field in (pos, vel, mass, density))
    result = dict(pos=pos.copy(), vel=vel.copy(), density=density.copy(), concentration=np.zeros_like(mass),
                  gradient=np.zeros_like(pos), shift=np.zeros_like(pos), density_gradient=np.zeros_like(pos),
                  vel_gradient=np.zeros((*pos.shape, 3)))
    sums = {key: np.zeros_like(result[key]) for key in ('gradient', 'density_gradient', 'vel_gradient')}
    radius2 = smoothing_length * smoothing_length
    peak = (315 / (64 * np.pi)) / (radius2 * smoothing_length)
    for env, flags in enumerate(valid):
        live = {index for index in np.flatnonzero(flags)
                if mass[env, index] > 0 and density[env, index] > 0
                and np.isfinite([mass[env, index], density[env, index], *pos[env, index], *vel[env, index]]).all()}
        for index in live:
            row = env, index
            result['concentration'][row] = mass[row] / density[row] * peak
            for first, second in pair[env, pair_valid[env]]:
                if index not in (first, second):
                    continue
                neighbor = second if first == index else first
                if neighbor not in live:
                    continue
                other = env, neighbor
                offset = pos[other] - pos[row]
                squared = dot(offset, offset)
                if squared >= radius2:
                    continue
                base = 1 - squared / radius2
                volume = mass[other] / density[other]
                result['concentration'][row] += volume * (peak * base * base * base)
                for axis in range(3):
                    term = volume * (6 * peak / radius2 * base * base * offset[axis])
                    for key, contribution in [('gradient', term),
                                              ('density_gradient', (density[other] - density[row]) * term),
                                              ('vel_gradient', (vel[other] - vel[row]) * term)]:
                        result[key][row][..., axis] += contribution
                        sums[key][row][..., axis] += abs(contribution)
            if fixed[row]:
                continue
            shift = -strength * radius2 * result['gradient'][row]
            normal = surface_normal[row].astype(float)
            if dot(normal, normal) > 0:
                normal /= np.sqrt(dot(normal, normal))
                if dot(normal, shift) > 0:
                    shift -= dot(normal, shift) * normal
            length = np.sqrt(dot(shift, shift))
            if length > max_shift:
                shift *= max_shift / length
            result['shift'][row] = shift
            result['pos'][row] += shift
            result['density'][row] += dot(result['density_gradient'][row], shift)
            for component in range(3):
                result['vel'][row][component] += dot(result['vel_gradient'][row][component], shift)
    return result, sums


def check(case):
    expected, sums = snapshot(**case)
    before = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    actual = sph_particle_shift(**case)
    for key, original in before.items():
        np.testing.assert_array_equal(case[key], original)
    still = ~np.any(expected['shift'], axis=-1)
    for key in ('pos', 'vel', 'density'):
        assert not np.shares_memory(actual[key], case[key])
        assert actual[key][still].tobytes() == case[key][still].tobytes()
    np.testing.assert_array_equal(actual['shift'][still], 0)
    for key, target in expected.items():
        value = actual[key]
        assert value.dtype == case['pos'].dtype and value.shape == target.shape
        if value.dtype == np.float64:
            np.testing.assert_array_equal(value, target, err_msg=key)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = sums.get(key, abs(target)) + 1
        ratio = abs(value[finite] - target[finite]) / (16 * np.finfo(np.float32).eps * scale[finite])
        assert np.all(ratio <= 1), key
    return actual


def test_snapshot_order(case):
    result = check(case)
    assert np.all(result['density'] != case['density'])
    for key in ('pos', 'vel'):
        assert np.all(np.any(result[key] != case[key], axis=-1))


def test_uniform_lattice(case):
    case['pos'][0, :, :] = [[0, 0, 0], [.5, 0, 0], [-.5, 0, 0], [0, 2, 0]]
    case['mass'].fill(.25)
    case['density'].fill(2)
    case['vel'].fill(1)
    result = check(case)
    np.testing.assert_array_equal(result['gradient'][0, [0, 3]], 0)
    np.testing.assert_array_equal(result['vel_gradient'], 0)
    np.testing.assert_array_equal(result['density_gradient'], 0)
    assert result['shift'][0, 1, 0] > 0 > result['shift'][0, 2, 0]


def test_cluster_cap(case):
    case['pos'] /= 8
    case['strength'] = 16
    result = check(case)
    lengths = np.sqrt(np.sum(result['shift'].astype(float)**2, axis=-1))
    assert np.all(abs(lengths - case['max_shift']) <= 16 * np.finfo(case['pos'].dtype).eps * case['max_shift'])
    assert np.all(np.sum(result['shift'] * result['gradient'], axis=-1) < 0)


def test_linear_fields(case):
    case['pos'][0, 1:] = .5 * np.eye(3)
    case['smoothing_length'] = 1.
    case['density'][:] = 4 + case['pos'] @ np.array([1, -2, 3])
    case['vel'][:] = case['pos'] @ np.array([[1, 2, 4], [-2, 0, 1], [3, 1, -1]])
    case['mass'][:] = case['density'] / (6 * (315 / (64 * np.pi)) * .75**2 * .25)
    result = check(case)
    point = result['pos'][0, 0].astype(float)
    for value, target in [(result['vel'][0, 0], point @ [[1, 2, 4], [-2, 0, 1], [3, 1, -1]]),
                          (result['density'][0, 0], 4 + point @ [1, -2, 3])]:
        assert np.all(abs(value - target) <= 16 * np.finfo(case['pos'].dtype).eps * (abs(target) + 1))


def test_surface(case):
    case['pair_valid'][:, 1:] = False
    case['surface_normal'][0, :2] = [-3, 0, 0]
    result = check(case)
    assert result['shift'][0, 0, 0] == 0 and result['shift'][0, 0, 1] < 0
    assert result['shift'][0, 1, 0] > 0


def test_block_outward(case):
    case['pair_valid'][:, 1:] = False
    case['pos'][0, 1] = [.25, 0, 0]
    case['surface_normal'][0, 0] = [-1, 0, 0]
    result = check(case)
    assert result['gradient'][0, 0, 0] > 0
    np.testing.assert_array_equal(result['shift'][0, 0], 0)


def test_nonfinite_neighbor(case):
    case['vel'][0, 1, 2] = np.nan
    case['density'][0, 2] = np.inf
    result = check(case)
    assert result['shift'][0, 0, 0] < 0
    np.testing.assert_array_equal(result['concentration'][0, 1:3], 0)


def test_fixed_source(case):
    case['fixed'][0, 1:] = True
    result = check(case)
    assert result['density'][0, 0] != case['density'][0, 0]


@pytest.mark.parametrize('key', ['strength', 'max_shift'])
def test_no_motion(case, key):
    case[key] = 0
    assert np.any(check(case)['gradient'])


def test_support_and_coincidence(case):
    case['pos'][0] = [[0, 0, 0], [0, 0, 0], [1.25, 0, 0], [-2, 0, 0]]
    result = check(case)
    np.testing.assert_array_equal(result['gradient'], 0)
    assert result['concentration'][0, 0] == result['concentration'][0, 1]


def test_invalid_and_padding(case):
    case['pos'][0, 0] = np.nan
    case['mass'][0, 1] = np.inf
    case['density'][0, 2] = 0
    case['valid'][0, 3] = False
    case['pair_valid'][0, 0] = False
    case['pair'][0, 0] = [-1, 999]
    np.testing.assert_array_equal(check(case)['concentration'], 0)


def test_empty_pairs(case):
    for key in ('pair', 'pair_valid'):
        case[key] = case[key][:, :0]
    assert np.all(check(case)['concentration'] > 0)


@pytest.mark.parametrize('count', [7, 129])
def test_batch(case, count):
    random = np.random.default_rng(220)
    for key, value in case.items():
        if isinstance(value, np.ndarray):
            case[key] = np.repeat(value, count, axis=0)
    case['pos'] += random.uniform(-.125, .125, case['pos'].shape)
    case['surface_normal'][:, 0] = [-2, -3, 1]
    case['fixed'][::5, 2] = True
    case['valid'][::3, 3] = False
    case['pair_valid'][::2, 1] = False
    case['pair'][:, -1] = [0, 1]
    check(case)


@pytest.mark.parametrize(('key', 'value'), [('smoothing_length', 0), ('strength', -1), ('max_shift', np.inf)])
def test_bad_parameter(case, key, value):
    case[key] = value
    with pytest.raises(ValueError):
        sph_particle_shift(**case)


@pytest.mark.parametrize('ends', [[1, 1], [-1, 2], [0, 4]])
def test_bad_pair(case, ends):
    case['pair'][0, 0] = ends
    with pytest.raises(ValueError):
        sph_particle_shift(**case)


CASES = [('uniform', 1), ('cluster', 7), ('surface', 7), ('blocked', 1), ('cap', 1), ('fixed', 7),
         ('invalid', 7), ('nonfinite', 7), ('disabled', 1), ('duplicate', 7), ('empty', 1), ('coincident', 7),
         ('strength', 7), ('max_shift', 1), ('support', 1), ('reorder', 7), ('two_steps', 129), ('mixed', 129)]


def _case(kind, nenv):
    pos = np.tile(np.array([[0, 0, 0], [.3, .12, -.1], [-.21, .24, .07], [.1, -.2, .35]], np.float32),
                  (nenv, 1, 1))
    pos[:, 2, 0] -= np.arange(nenv, dtype=np.float32) / 1024
    vel = pos @ np.array([[1, 2, -1], [-2, 0, .25], [3, 1, -1]], np.float32)
    density = 2 + pos @ np.array([1, -.5, .75], np.float32)
    mass = np.tile(np.array([.18, .25, .31, .23], np.float32), (nenv, 1))
    valid = np.ones_like(mass, bool)
    fixed = np.zeros_like(valid)
    normal = np.zeros_like(pos)
    pair = np.tile(np.array([[0, 1], [2, 0], [0, 3], [1, 2], [3, 1], [2, 3]], np.int32), (nenv, 1, 1))
    enabled = np.ones(pair.shape[:2], bool)
    options = dict(smoothing_length=1.1, strength=.06, max_shift=.04)
    if kind == 'uniform':
        pos[0] = [[0, 0, 0], [.5, 0, 0], [-.5, 0, 0], [0, 2, 0]]
        mass.fill(.25)
        density.fill(2)
        vel.fill(1)
    elif kind == 'cluster':
        pos /= 8
    elif kind in ('surface', 'blocked'):
        enabled[:, 1:] = False
        normal[:, :2] = [-3, 0, 0]
        if kind == 'blocked':
            pos[:, 1, 1:] = 0
            normal[:, 0, 0] = -1
    elif kind == 'cap':
        options['strength'] = 3.
    elif kind == 'fixed':
        fixed[:, 1:] = True
        normal[:, 1:] = np.nan
        vel[:, 1, 0] = -0.
    elif kind == 'invalid':
        valid[0, 1] = False
        mass[1, 2] = 0
        density[2, 3] = -1
        valid[-1] = False
    elif kind == 'nonfinite':
        pos[0, 1, 2] = np.inf
        vel[1, 2, 0] = np.nan
        density[2, 3] = -np.inf
        mass[3, 1] = np.nan
    elif kind == 'disabled':
        enabled.fill(False)
        pair.fill(-1)
    elif kind == 'duplicate':
        pair[:, 1] = [1, 0]
        pair[:, 2] = [0, 1]
    elif kind == 'empty':
        pair, enabled = pair[:, :0], enabled[:, :0]
    elif kind == 'coincident':
        pos[:, 1] = pos[:, 0]
    elif kind in ('strength', 'max_shift'):
        options[kind] = 0.
    elif kind == 'support':
        pos[0, 1:] = np.eye(3)
        options['smoothing_length'] = 1.
    elif kind in ('mixed', 'two_steps'):
        fixed[::3, 2] = True
        pair[1::2] = pair[1::2, ::-1, ::-1].copy()
        enabled[::5, 1:3] = False
        normal[::4, 0] = [-2, -3, 1]
        pair[-1, 0] = [3, 2]
    return dict(pos=pos, vel=vel, density=density, mass=mass, valid=valid, fixed=fixed, surface_normal=normal,
                pair=pair, pair_valid=enabled, **options)


def _check(actual, expected):
    assert actual.keys() == expected.keys()
    stationary = ~np.any(expected['shift'], axis=-1)
    np.testing.assert_array_equal(actual['shift'][stationary], 0)
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        if name in ('pos', 'vel', 'density'):
            same = stationary & np.isfinite(target.reshape(*stationary.shape, -1)).all(-1)
            np.testing.assert_array_equal(value[same].view(np.uint32), target[same].view(np.uint32))
        ref = target[finite].astype(np.float64)
        ratio = abs(value[finite] - ref) / (16 * np.finfo(np.float32).eps * (abs(ref) + 1))
        assert np.all(ratio <= 1), name


def _exercise(kind, nenv, launch):
    case = _case(kind, nenv)
    before = {name: np.copy(value) for name, value in case.items()}
    expected = reference(**case)
    actual = launch(case)
    _check(actual, expected)
    for name, value in case.items():
        np.testing.assert_array_equal(value, before[name])
    if kind == 'reorder':
        case['pair'] = case['pair'][:, ::-1, ::-1]
        case['pair_valid'] = case['pair_valid'][:, ::-1]
        reordered = launch(case)
        _check(reordered, reference(**case))
        _check(reordered, expected)
    elif kind == 'two_steps':
        case['pair'] = case['pair'][:, ::-1]
        case['pair_valid'] = case['pair_valid'][:, ::-1]
        fields = ('pos', 'vel', 'density')
        second = launch({**case, **{name: actual[name] for name in fields}})
        _check(second, reference(**{**case, **{name: expected[name] for name in fields}}))
        for name in fields:
            assert np.any(second[name][-1] != actual[name][-1])
    elif kind == 'surface':
        assert np.all(actual['shift'][:, 0, 1] < 0) and np.all(actual['shift'][:, 1, 0] > 0)
    elif kind == 'cap':
        lengths = np.linalg.norm(actual['shift'].astype(float), axis=-1)
        assert np.all(abs(lengths - case['max_shift']) <= 16 * np.finfo(np.float32).eps * case['max_shift'])
    elif kind == 'uniform':
        np.testing.assert_array_equal(actual['gradient'][0, 0], 0)
        np.testing.assert_array_equal(actual['vel_gradient'], 0)
        np.testing.assert_array_equal(actual['density_gradient'], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('kind,nenv', CASES)
def test_nki(kind, nenv):
    from neuron_sim.sph.core.sph_particle_shift import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def launch(case):
        with simulator_only():
            return kernel.sph_particle_shift(**case)

    _exercise(kind, nenv, launch)


@pytest.mark.compiled
@pytest.mark.parametrize('kind,nenv', CASES)
def test_compiler(kind, nenv, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_particle_shift import kernel

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.fresh()
    launches = count()

    def launch(case):
        data = kernel._pack(**case)
        leaf = kernel.build(nparticle=data.mass.shape[1], nslot=data.pair.shape[1])
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        batches = []
        for args in leaf.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(leaf.function, *args, simulate_compiled=True,
                                                  artifacts_dir=str(folder))
            assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        result = {}
        for name, parts in zip(leaf.writes, zip(*batches, strict=True), strict=True):
            values = np.concatenate(parts)[:nenv, 0]
            assert values.dtype == np.float32
            if name in ('density', 'concentration'):
                values = values[..., 0]
            if name == 'vel_gradient':
                values = values.reshape(nenv, data.mass.shape[1], 3, 3)
            result[name] = values
        return result

    _exercise(kind, nenv, launch)
