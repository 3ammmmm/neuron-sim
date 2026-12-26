"""Closed-form plane sections for SPH wetting.

Check physical NKI and trn2 launches against the reference, including the tail batch.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_wetting.reference import sph_wetting
from tests.support import compiled


def planes(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array(values, kind)[None], count, axis=0)

    points = [[0, 0, 0], [-.25, .125, 0], [-.25, -.125, 0], [3, 0, 0], [2.75, .125, 0], [2.75, -.125, 0]]
    samples = [[offset + shift, -depth, -height] for offset in (0, 3)
               for depth, height in ((0, .25), (.25, 0)) for shift in (-.125, .125)]
    ids = batch([[1, 2], [-1, -1], [-1, -1], [4, 5], [-1, -1], [-1, -1]], int)
    pairs = batch([[3 * (sample // 4), sample] for sample in range(8)], int)
    return dict(pos=batch(points), mass=batch([2, 1, 1, 1, 2, 2]), density=batch([2] * 6),
                valid=batch([True] * 6, bool), material=batch([0, 0, 0, 1, 1, 1], int),
                neighbor_id=ids, neighbor_valid=ids >= 0, boundary_pos=batch(samples),
                boundary_volume=batch([.5, .5, 1, 1] * 2), boundary_valid=batch([True] * 8, bool),
                wall_id=batch([0, 0, 1, 1] * 2, int), pair=pairs, pair_valid=batch([True] * 8, bool),
                smoothing_length=1, surface_tension=.25, gradient_threshold=.01,
                contact_angle=np.array([[.6, 2.4], [2., 1.]], dtype))


def compare(value, expected, scale=None):
    if value.dtype != np.float32:
        np.testing.assert_array_equal(value, expected)
        return
    bound = 16 * np.finfo(np.float32).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(value.astype(float) - expected) / bound
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotated_planes(dtype, count):
    data = planes(dtype, count)
    frames = np.array([np.roll(np.eye(3), env % 3, axis=1) for env in range(count)])
    if dtype == np.float32:
        frames[1::3] = [[.8, .6, 0], [-.36, .48, .8], [.48, -.64, .6]]
    for key in ('pos', 'boundary_pos'):
        data[key] = (data[key] @ frames).astype(dtype)
    data['material'][1::2, [0, 3]] = [1, 0]
    result = sph_wetting(**data)
    normal = np.zeros((count, 6, 3))
    normal[:, [0, 3]] = frames[:, None, 0]
    gradient = -normal.copy()
    base = 945 / (32 * math.pi) * (59 / 64) ** 2 / 4
    gradient[:, 0] *= base
    gradient[:, 3] *= 2 * base
    wall = np.zeros((count, 6, 2, 3))
    wall[:, [0, 3]] = frames[:, None, [2, 1]]
    line = np.zeros_like(wall)
    line[:, [0, 3], 0] = frames[:, None, 1]
    line[:, [0, 3], 1] = -frames[:, None, 2]
    tangent = np.repeat(normal[:, :, None], 2, axis=2)
    target = np.zeros_like(wall)
    forces = np.zeros_like(wall)
    for env in range(count):
        for particle in (0, 3):
            for owner in (0, 1):
                angle = float(data['contact_angle'][owner, data['material'][env, particle]])
                target[env, particle, owner] = (np.sin(angle) * frames[env, 0]
                                                + np.cos(angle) * frames[env, 2 - owner])
                magnitude = .25 * base**2 * (owner + 1) * np.cos(angle)
                forces[env, particle, owner] = magnitude * frames[env, 0]
    expected = dict(normal=normal, gradient=gradient, wall_normal=wall, line=line, tangent=tangent,
                    target_normal=target, contact_force=forces, force=forces.sum(2), reaction=-forces.sum(1),
                    contact=np.any(wall != 0, axis=-1))
    scales = dict(force=abs(forces).sum(2), reaction=abs(forces).sum(1))
    for key, reference in expected.items():
        value = result[key]
        assert value.dtype == (bool if key == 'contact' else dtype)
        assert value.shape == reference.shape
        compare(value, reference, scales.get(key))
    balance = (result['force'][:, 0] + result['force'][:, 3]) + result['reaction'].sum(1)
    if dtype == np.float32:
        compare(balance, np.zeros_like(balance), abs(forces).sum((1, 2)) * 2)
        strengths = np.linalg.norm(gradient, axis=-1)
        wall_strengths = np.linalg.norm(wall, axis=-1) * [base, 2 * base]
        threshold = data['gradient_threshold']
        values = np.concatenate((strengths.ravel(), wall_strengths.ravel()))
        near = np.count_nonzero(abs(values - threshold) < 16 * np.finfo(dtype).eps * (threshold + 1))
        assert near <= .01 * values.size
    else:
        np.testing.assert_array_equal(result['contact_force'].sum(1), -result['reaction'])
        np.testing.assert_array_equal(result['contact_force'].sum(2), result['force'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('angle', [0., 0.7, 2.5, math.pi])
def test_young_direction(dtype, angle):
    data = planes(dtype)
    data['contact_angle'][0, 0] = angle
    data['pair_valid'][:, 2:] = False
    data['neighbor_valid'][:, 0, 1] = False
    data['pos'][0, 1] = [-.375, 0, -.5]
    result = sph_wetting(**data)
    coefficient = 945 / (32 * math.pi)
    radial = .5 * coefficient * (39 / 64) ** 2
    horizontal, vertical = radial * .375, radial * .5
    norm = math.sqrt(horizontal**2 + vertical**2)
    wall_strength = coefficient * (59 / 64) ** 2 / 4
    length = norm * wall_strength * (horizontal / norm)
    force = .25 * length * (np.cos(float(data['contact_angle'][0, 0])) - vertical / norm)
    compare(result['normal'][0, 0], np.array([horizontal / norm, 0, vertical / norm]))
    compare(result['force'][0, 0], np.array([force, 0, 0]))
    assert (result['force'][0, 0, 0] > 0) == (angle == 0)
    np.testing.assert_array_equal(result['force'][0, 0], -result['reaction'][0, 0])
    np.testing.assert_array_equal(result['reaction'][0, 1], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['empty', 'padding', 'parallel', 'opposite', 'cancel', 'outside', 'threshold'])
def test_no_contact(dtype, mode):
    data = planes(dtype)
    if mode == 'empty':
        data['pair'] = data['pair'][:, :0]
        data['pair_valid'] = data['pair_valid'][:, :0]
    elif mode == 'padding':
        data['pair_valid'].fill(False)
        data['pair'].fill(-91)
    elif mode in ('parallel', 'opposite'):
        data['pair_valid'][:, [2, 3, 6, 7]] = False
        data['pos'][0, [1, 2, 4, 5], 0] += .25
        data['pos'][0, [1, 2, 4, 5], 2] = .25 if mode == 'opposite' else -.25
    elif mode == 'cancel':
        data['pos'][0, [2, 5], 0] += .5
    elif mode == 'outside':
        data['boundary_pos'][:, :, 2] = -2
    else:
        data['gradient_threshold'] = 10
    result = sph_wetting(**data)
    for key in ('contact', 'contact_force', 'line', 'target_normal', 'tangent', 'force', 'reaction'):
        np.testing.assert_array_equal(result[key], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_invalid_particles_and_samples(dtype):
    data = planes(dtype)
    data['valid'][0, 0] = False
    data['material'][0, 0] = -1
    data['pos'][0, 0] = np.nan
    data['boundary_valid'][0, 4] = False
    data['wall_id'][0, 4] = -1
    data['boundary_volume'][0, 5] = np.nan
    result = sph_wetting(**data)
    np.testing.assert_array_equal(np.argwhere(result['contact']), [[0, 3, 1]])
    np.testing.assert_array_equal(result['force'][0, 0], 0)
    assert result['force'][0, 3, 0] > 0
    np.testing.assert_array_equal(result['reaction'][0, 1], -result['force'][0, 3])
    data['mass'][0, 4] = 0
    data['density'][0, 5] = np.inf
    np.testing.assert_array_equal(sph_wetting(**data)['gradient'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_wall_balance(dtype):
    data = planes(dtype)
    data['material'].fill(0)
    data['pos'] *= 2
    data['boundary_pos'] *= 2
    data['smoothing_length'] = 2
    result = sph_wetting(**data)
    base = 945 / (32 * math.pi) * (59 / 64) ** 2 / 64
    expected = -.5 * base**2 * np.array([1, 2]) * np.cos(data['contact_angle'][:, 0].astype(float))
    compare(result['reaction'][0, :, 0], expected)
    np.testing.assert_array_equal(result['force'].sum(1), -result['reaction'].sum(1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_tension(dtype):
    data = planes(dtype)
    data['surface_tension'] = 0
    result = sph_wetting(**data)
    assert result['contact'].sum() == 4
    np.testing.assert_array_equal(result['force'], 0)
    np.testing.assert_array_equal(result['reaction'], 0)


def _scene(case, nenv):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    data = dict(pos=batch([[0, 0, 0], [-.25, .125, 0], [-.375, -.125, .125]]),
                mass=batch([1, 1.5, .875]), density=batch([2, 3, 2.5]), valid=batch([1, 1, 1], bool),
                material=batch([0, 1, 0], int), neighbor_id=batch([[1, 2], [0, 2], [1, 0]], int),
                neighbor_valid=batch([[1, 1]] * 3, bool),
                boundary_pos=batch([[0, 0, -.25], [-.25, -.25, 0], [-.375, .125, -.125]]),
                boundary_volume=batch([.5, .625, .25]), boundary_valid=batch([1, 1, 1], bool),
                wall_id=batch([0, 1, 0], int), pair=batch([[0, 0], [1, 2], [0, 1], [2, 1], [0, 2]], int),
                pair_valid=batch([1] * 5, bool), smoothing_length=1.125, surface_tension=.375,
                contact_angle=np.array([[.45, 2.55], [2.1, 1.2]], np.float32), gradient_threshold=.01)
    env = np.arange(nenv)
    data['mass'][:, 0] += env / 256
    data['material'][1::2] = [1, 0, 1]
    data['wall_id'][2::3] = [1, 0, 1]
    if case == 'empty':
        data['neighbor_id'] = np.empty((nenv, 3, 0), int)
        data['neighbor_valid'] = np.empty((nenv, 3, 0), bool)
    elif case == 'parallel':
        data['pos'][:, :, 1:] = 0
        data['boundary_pos'][:, :, 1:] = 0
        data['boundary_pos'][:, 0, 0] = .25
    elif case == 'masked':
        data['neighbor_valid'][:, 0, 1] = False
        data['neighbor_id'][:, 0, 1] = 999
        data['pair_valid'][:, 2] = False
        data['pair'][:, 2] = [-1, 999]
        data['density'][::3, 2] = 0
        data['valid'][1::3, 2] = False
        data['pos'][2::3, 2] = np.nan
        data['boundary_volume'][::2, 1] = np.inf
        data['boundary_valid'][1::2, 1] = False
    elif case == 'cutoff':
        data['gradient_threshold'] = .4
        data['pos'][::2, 2] = [1.125, 0, 0]
        data['boundary_pos'][1::2, 0] = [0, 0, -1.125]
    elif case == 'repeated':
        data['pair'][:, 4] = [0, 0]
        data['neighbor_id'][:, 1] = [2, 2]
        data['contact_angle'][:] = [[0, np.pi], [np.pi / 2, .8]]
    elif case == 'multiwall':
        data['pair'][1::2, 1] = [2, 0]
        data['neighbor_id'][2::3, 0] = [2, 2]
        data['boundary_pos'][:, 2, 1] += env / 2048
    elif case == 'inclined':
        data['pair'] = batch([[2, 0], [0, 1], [1, 0]], int)
        data['pair_valid'] = batch([True] * 3, bool)
        data['wall_id'][:] = 0
        data['contact_angle'] = data['contact_angle'][:1]
        data['boundary_pos'][:, 0] = [.0625, -.125, -.25]
        data['gradient_threshold'] = 0
    return data


def _compare(case, actual, expected):
    assert actual.keys() == expected.keys()
    np.testing.assert_array_equal(actual['contact'], expected['contact'], strict=True)
    if case in ('empty', 'parallel'):
        assert not actual['contact'].any() and actual['wall_normal'].any()
        assert actual['normal'].any() == (case == 'parallel')
    else:
        assert actual['contact'].any() and actual['reaction'].any()
    if case == 'multiwall':
        assert actual['contact'][-1, 0].all() and actual['contact'][-1, :, 0].sum() >= 2
        assert not np.array_equal(actual['reaction'][0], actual['reaction'][-1])
    for name, reference in expected.items():
        if name == 'contact':
            continue
        value = actual[name]
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        assert np.isfinite(value).all()
        if name in ('line', 'tangent', 'target_normal', 'contact_force'):
            assert not value[~expected['contact']].any()
        if name in ('normal', 'wall_normal', 'force', 'reaction'):
            assert not value[~reference.any(axis=-1)].any()
        scale = np.abs(reference.astype(float))
        if name in ('force', 'reaction'):
            scale = np.abs(expected['contact_force'].astype(float)).sum(axis=2 if name == 'force' else 1)
        ratio = np.abs(value.astype(float) - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], reference[worst])


def _launch(data, expected, level, tmp_path):
    from neuron_sim.sph.boundary.sph_wetting import kernel

    leaf, fields = kernel.prepare(**data)
    assert leaf.writes == tuple(expected)
    chunks = {name: [] for name in expected}
    for start, args in zip(range(0, fields.nenv, 128), leaf.batches(fields), strict=True):
        if level == 'nki':
            outputs = leaf.simulate_batch(*args)
        else:
            compiler = compiled.namespace()
            folder = tmp_path / str(start)
            folder.mkdir()
            neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and 'bir_sim finished' in log
        for name, tile in zip(leaf.writes, outputs, strict=True):
            assert tile.shape[:2] == (128, 1)
            if name == 'contact':
                assert tile.dtype == np.int32 and np.isin(tile, [0, 1]).all()
                tile = tile.astype(bool)
            values = tile.reshape(128, *expected[name].shape[1:])
            rows = min(128, fields.nenv - start)
            chunks[name].append(values[:rows])
            if rows < 128:
                np.testing.assert_array_equal(values[rows:], np.broadcast_to(chunks[name][0][0], values[rows:].shape))
    return {name: np.concatenate(parts) for name, parts in chunks.items()}


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [('empty', 1), ('parallel', 7), ('masked', 7), ('cutoff', 7),
                                       ('repeated', 1), ('inclined', 7), ('multiwall', 129)])
def test_wetting(level, case, nenv, tmp_path):
    data = _scene(case, nenv)
    expected = sph_wetting(**data)
    _compare(case, _launch(data, expected, level, tmp_path), expected)
