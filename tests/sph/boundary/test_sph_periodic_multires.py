"""Enumerate neighboring boxes and evaluate directed Poly6 forces independently.

Run the same particle states through NKI and compiled trn2 instructions.
"""

import math
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.boundary.sph_periodic_multires.static import BINDING, float32_inputs
from neuron_sim.sph.boundary.sph_periodic_multires import reference as numpy_ref
from neuron_sim.sph.boundary.sph_periodic_multires.reference import sph_periodic_multires as reference
from tests.support import compiled as compiled_support


def _scene(dtype, nenv=1, size=4):
    data = float32_inputs(nenv)
    for key, value in data.items():
        if value.dtype.kind == 'f':
            value = value.astype(dtype)
        data[key] = value[:, :size].copy() if value.ndim >= 2 else value
    return data


def _reference(data):
    pos = data['pos'].astype(float)
    vel = data['vel'].astype(float)
    mass = data['mass'].astype(float)
    nenv, size = mass.shape
    radius, rest, stiffness = (np.broadcast_to(np.asarray(data[key], float), mass.shape)
                               for key in ('smoothing_length', 'reference_density', 'pressure_coefficient'))
    applied = np.broadcast_to(np.asarray(data['external_force'], float), pos.shape)
    steps = np.broadcast_to(np.asarray(data['dt'], float), (nenv,))
    origin, length = data['origin'].astype(float), data['box_size'].astype(float)
    crossings = data.get('crossings', np.zeros_like(pos, np.int64)).astype(np.int64)
    bad = data['valid'] & (~np.isfinite(mass) | (mass <= 0))
    active = data['valid'] & ~bad

    def wrap():
        for env, target in zip(*np.nonzero(active), strict=True):
            for axis in np.flatnonzero(data['periodic']):
                index = env, target, axis
                while pos[index] < origin[axis]:
                    pos[index] += length[axis]
                    crossings[index] -= 1
                while pos[index] >= origin[axis] + length[axis]:
                    pos[index] -= length[axis]
                    crossings[index] += 1

    wrap()
    wrapped = pos.copy()
    choices = [(0, -1, 1) if enabled else (0,) for enabled in data['periodic']]
    images = np.array(list(product(*choices))) * length
    edges = list(combinations(range(size), 2))
    pair = np.tile(np.array(edges, np.int32).reshape(-1, 2), (nenv, 1, 1))
    neighbor = np.zeros((nenv, size, size), bool)
    weight = np.zeros(neighbor.shape)
    offset = np.zeros((*neighbor.shape, 3))
    grad = np.zeros_like(offset)
    directed = np.zeros_like(offset)
    density = np.zeros_like(mass)
    pressure = np.zeros_like(mass)
    near = 0
    for env in range(nenv):
        live = np.flatnonzero(active[env])
        for target in live:
            index = env, target
            support = radius[index]
            norm = 315 / (64 * math.pi * support**9)
            for source in live:
                slot = env, target, source
                candidates = pos[index] - (pos[env, source] + images)
                distances = np.sum(candidates**2, axis=1)
                best = np.argmin(distances)
                offset[slot] = candidates[best]
                gap = support**2 - distances[best]
                near += int(abs(gap) < 16 * np.finfo(np.float32).eps * (support**2 + 1))
                if gap > 0:
                    neighbor[slot] = True
                    weight[slot] = norm * gap**3
                    grad[slot] = -6 * norm * gap**2 * offset[slot]
                    density[index] += mass[env, source] * weight[slot]
            pressure[index] = stiffness[index] * (density[index] - rest[index])
        for target in live:
            for source in live:
                for owner in (target, source):
                    index = env, owner
                    support = radius[index]
                    delta = offset[env, target, source]
                    gap = max(0, support**2 - delta @ delta)
                    slope = 945 * gap**2 / (32 * math.pi * support**9)
                    directed[env, target, source] += (mass[env, target] * mass[env, source]
                                                      * pressure[index] / density[index]**2 * slope * delta)
    linked = neighbor | neighbor.transpose(0, 2, 1)
    count = linked.sum(axis=2, dtype=np.int32) - active
    pair_valid = np.zeros(pair.shape[:2], bool)
    pair_force = np.zeros((*pair.shape, 3))
    displacement = np.zeros((*pair.shape[:2], 3))
    for slot, (left, right) in enumerate(edges):
        pair_valid[:, slot] = linked[:, left, right]
        displacement[:, slot] = offset[:, left, right]
        pair_force[:, slot, 0] = directed[:, left, right]
        pair_force[:, slot, 1] = directed[:, right, left]
    force = directed.sum(axis=2)
    external = np.where(active[..., None], applied, 0)
    total_force = force + external
    for env, target in zip(*np.nonzero(active), strict=True):
        index = env, target
        vel[index] += steps[env] * total_force[index] / mass[index]
        pos[index] += steps[env] * vel[index]
    wrap()
    if data['pos'].dtype == np.float32:
        assert near <= .01 * neighbor.size
    result = dict(wrapped_pos=wrapped, pair=pair, displacement=displacement, neighbor_valid=neighbor,
                  pair_valid=pair_valid, weight=weight, grad=grad, density=density, pressure=pressure,
                  pair_force=pair_force, force=force, count=count, total_force=total_force,
                  pos=pos, vel=vel, crossings=crossings, bad_mass=bad)
    magnitude = np.abs(directed).sum(axis=2)
    return result, dict(force=magnitude, total_force=magnitude + abs(external))


def _reference_check(data):
    expected, scales = _reference(data)
    dtype = data['pos'].dtype
    snapshot = {key: np.copy(value) for key, value in data.items()}
    with np.errstate(all='raise'):
        actual = numpy_ref.sph_periodic_multires(**data)
    for key, value in snapshot.items():
        assert_array_equal(data[key], value)
    assert tuple(actual) == BINDING.writes
    peak = 0
    for key, ref in expected.items():
        value = actual[key]
        assert value.shape == ref.shape
        if ref.dtype.kind != 'f':
            assert_array_equal(value, ref, strict=True, err_msg=key)
            continue
        assert value.dtype == dtype
        finite = np.isfinite(ref)
        assert_array_equal(value[~finite], ref[~finite])
        bound = 16 * np.finfo(dtype).eps * (scales.get(key, abs(ref))[finite] + 1)
        ratio = np.max(abs(value[finite].astype(float) - ref[finite]) / bound, initial=0)
        assert ratio <= 1, (key, ratio)
        peak = max(peak, ratio)
    assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    inactive = ~data['valid'] | expected['bad_mass']
    for key in ('pos', 'vel'):
        assert actual[key][inactive].tobytes() == data[key][inactive].tobytes()
    assert_array_equal(actual['force'][expected['count'] == 0], 0)
    assert_array_equal(actual['pair_force'][~expected['pair_valid']], 0)
    assert_array_equal(actual['weight'][~expected['neighbor_valid']], 0)
    assert_array_equal(actual['grad'][~expected['neighbor_valid']], 0)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_corner_batch(dtype, nenv):
    data = _scene(dtype, nenv)
    assert numpy_ref.BINDING is BINDING and tuple(data) == BINDING.reads
    assert BINDING.segment == 'sph_periodic_multires'
    data['external_force'][:, 0, 1] = np.arange(nenv) / 16
    result = _reference_check(data)
    assert_array_equal(result['displacement'][0, 0], [.25, .25, .25])
    assert not result['neighbor_valid'][0, 0, 1] and result['neighbor_valid'][0, 1, 0]
    assert result['pair_valid'][0, 0] and np.all(result['pair_force'][0, 0, 0] != 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axes', list(product([False, True], repeat=3)))
def test_periodic_axes(dtype, axes):
    data = _scene(dtype, 129, 2)
    data['periodic'][:] = axes
    data['pos'][:, 0] += [4, -6, 8]
    result = _reference_check(data)
    assert bool(result['pair_valid'][0, 0]) == all(axes)
    offsets = .125 + np.arange(129, dtype=dtype)[:, None] / 512
    data['pos'][:, 0, ~data['periodic']] = data['pos'][:, 1, ~data['periodic']] + offsets
    assert _reference_check(data)['pair_valid'][0, 0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dense_mixed_pressure(dtype):
    data = _scene(dtype, 129)
    rng = np.random.default_rng(65)
    data['pos'][:] = rng.integers(-12, 13, data['pos'].shape) / 32
    data['vel'][:] = rng.integers(-8, 9, data['vel'].shape) / 16
    data['smoothing_length'][:] = rng.choice([.8125, 1.125, 1.25, 1.5], data['mass'].shape)
    data['reference_density'][:] = [.5, 4, 2, 5]
    data['valid'][::3, 2] = False
    data['valid'][0] = False
    result = _reference_check(data)
    assert result['pair_valid'].all(axis=1).any()
    assert result['pressure'].min() < 0 < result['pressure'].max()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_half_period_and_many_images(dtype):
    data = _scene(dtype, size=2)
    data['pos'][0] = [[0, 1.5, 0], [1, 0, 2]]
    data['smoothing_length'][:] = [5, 6]
    result = _reference_check(data)
    assert_array_equal(result['displacement'][0, 0], [-1, 1.5, -2])
    assert_array_equal(result['count'], [[1, 1]])
    data['pos'] = data['pos'][:, ::-1]
    assert_array_equal(_reference_check(data)['displacement'][0, 0], [1, -1.5, 2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_permutation(dtype):
    data = _scene(dtype, 7)
    data['smoothing_length'][:] = [1, .875, 1, 1.25]
    original = _reference_check(data)
    order = [2, 3, 1, 0]
    for key, value in data.items():
        if value.ndim >= 2:
            data[key] = value[:, order]
    permuted = _reference_check(data)
    for key in ('density', 'pressure', 'count', 'force', 'pos', 'vel'):
        assert_array_equal(permuted[key], original[key][:, order])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inactive_and_bad_mass(dtype):
    data = _scene(dtype, 7)
    data['valid'][:, 0] = False
    data['mass'][:, :3] = [np.nan, 0, -1]
    data['mass'][::2, 2] = np.inf
    data['pos'][:, :3] = [np.nan, np.inf, -8]
    data['vel'][:, :3] = -0.
    data['smoothing_length'][:, :3] = np.nan
    data['external_force'][:, :3] = np.nan
    data['crossings'][:] = 9
    _reference_check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 4])
def test_isolated(dtype, size):
    data = _scene(dtype, size=size)
    data.update(smoothing_length=.25, dt=0, external_force=[1, 2, 3])
    data.pop('crossings')
    result = _reference_check(data)
    assert not result['pair_valid'].any()
    assert_array_equal(result['force'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coincident_images(dtype):
    data = _scene(dtype, size=2)
    data['pos'][0, 1] = data['pos'][0, 0] + data['box_size']
    result = _reference_check(data)
    assert result['neighbor_valid'].all()
    assert_array_equal(result['force'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_open_support_boundary(dtype):
    data = _scene(dtype, 129, 2)
    data['pos'][0] = [[0, 0, 0], [1.5, 0, 0]]
    data['smoothing_length'][0] = .5
    assert not _reference_check(data)['pair_valid'][0, 0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rewrap_and_rebuild(dtype):
    data = _scene(dtype, 7, 2)
    data['origin'][:] = [-1, -2, -3]
    data['pos'][:] = [[1, -2, 1], [-4.75, 4, -7]]
    data['vel'][:] = [[8, -12, 16], [-8, 12, -16]]
    data['crossings'][:] = -2
    data['dt'] = np.arange(7, dtype=dtype) / 8
    data['smoothing_length'][:] = .125
    first = _reference_check(data)
    for key in ('pos', 'vel', 'crossings'):
        data[key] = first[key]
    data['smoothing_length'][:] = [.875, .125]
    data['dt'][:] = 1/64
    assert _reference_check(data)['pair_valid'].any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('key', ['box_size', 'smoothing_length', 'origin', 'pos', 'crossings'])
def test_invalid_inputs(dtype, key):
    data = _scene(dtype)
    data[key] = data[key].astype(dtype)
    data[key].flat[0] = np.nan
    with pytest.raises(ValueError):
        numpy_ref.sph_periodic_multires(**data)


TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, monkeypatch, tmp_path):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.namespace()

    def compiled(leaf, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _kernel_check(actual, expected, data):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    endpoints = expected['pair'][0]
    squared = np.sum(expected['displacement'] ** 2, axis=-1)
    cutoff = np.broadcast_to(data['smoothing_length'], data['mass'].shape)[:, endpoints] ** 2
    near = np.count_nonzero(abs(squared[..., None] - cutoff) < TOL * (cutoff + 1))
    assert near * 100 <= cutoff.size
    magnitude = np.zeros_like(expected['force'], dtype=float)
    for slot, ids in enumerate(endpoints):
        magnitude[:, ids] += abs(expected['pair_force'][:, slot].astype(float))
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape and value.dtype == target.dtype, name
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(value, target, err_msg=name)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite], err_msg=name)
        scale = abs(target.astype(float))
        if name == 'force':
            scale = magnitude
        elif name == 'total_force':
            scale = abs(expected['force'].astype(float)) + abs(np.where(
                (data['valid'] & ~expected['bad_mass'])[..., None], data['external_force'], 0.))
        ratio = abs(value[finite].astype(float) - target[finite]) / (TOL * (scale[finite] + 1))
        assert np.all(ratio <= 1), name
    np.testing.assert_array_equal(actual['pair_force'][:, :, 0], -actual['pair_force'][:, :, 1])
    inactive = ~data['valid'] | expected['bad_mass']
    for name in ('wrapped_pos', 'pos', 'vel'):
        np.testing.assert_array_equal(actual[name][inactive].view(np.uint32), expected[name][inactive].view(np.uint32))


def _run(launch, data, leaf=None):
    from neuron_sim.sph.boundary.sph_periodic_multires import kernel

    assert kernel.BINDING is BINDING
    packed = kernel.pack(**data)
    count = packed.mass.shape[1]
    leaf = leaf or kernel.build(count)
    chunks = []
    for index, args in enumerate(leaf.batches(packed)):
        size = min(128 * leaf.G, packed.nenv - index * 128 * leaf.G)
        outputs = launch(leaf, args)
        for name, tile in zip(BINDING.writes, outputs, strict=True):
            if name in ('neighbor_valid', 'pair_valid', 'bad_mass'):
                assert tile.dtype == np.int32 and ((tile == 0) | (tile == 1)).all()
        chunks.append(kernel.unpack(outputs, size, count))
    result = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in BINDING.writes}
    _kernel_check(result, reference(**data), data)
    return result


def test_corner_one_sided(launch):
    result = _run(launch, float32_inputs())
    np.testing.assert_array_equal(result['displacement'][0, 0], [.25, .25, .25])
    assert not result['neighbor_valid'][0, 0, 1] and result['neighbor_valid'][0, 1, 0]
    assert result['pair_valid'][0, 0] and result['pair_force'][0, 0].any()


def test_half_box_no_duplicate_images(launch):
    data = float32_inputs(7)
    data['pos'][:, :2] = [[0, 1.5, 0], [1, 0, 2]]
    data['pos'][1::2, :2] = data['pos'][1::2, 1::-1].copy()
    data['smoothing_length'][:] = [5, 6, 7, 8]
    result = _run(launch, data)
    np.testing.assert_array_equal(result['displacement'][:2, 0], [[-1, 1.5, -2], [1, -1.5, 2]])
    np.testing.assert_array_equal(result['count'], 3)
    assert result['pair'].shape == (7, 6, 2)


@pytest.mark.simulator
def test_runtime_rebuild(launch):
    from neuron_sim.sph.boundary.sph_periodic_multires import kernel

    data = float32_inputs(7)
    leaf = kernel.build(4)
    before = _run(launch, data, leaf)
    data['pos'][:, 1] = [1.25, 2, 2]
    moved = _run(launch, data, leaf)
    assert before['pair_valid'][:, 0].all() and not moved['pair_valid'][:, 0].any()
    data['valid'][1::2, 2] = False
    data['smoothing_length'][::2, 0] = 1.25
    after = _run(launch, data, leaf)
    assert not moved['neighbor_valid'][:, 0, 2].any()
    assert after['neighbor_valid'][0, 0, 2] and not after['neighbor_valid'][1, 0, 2]


def test_entry_exit_and_history(launch):
    data = float32_inputs(7)
    data['origin'][:] = [-1, -2, -3]
    data['pos'][:, :2] = [[1, -2, 1], [-4.75, 4, -7]]
    data['vel'][:, :2] = [[8, -12, 16], [-8, 12, -16]]
    data['crossings'][:] = [2**48 - 1, -2**40, -1]
    data.update(dt=np.arange(7, dtype=np.float32) / 8, smoothing_length=np.float32(.125))
    result = _run(launch, data)
    np.testing.assert_array_equal(result['crossings'][0, 0], [2**48, -2**40, 0])


def test_partial_periodic_external(launch):
    data = float32_inputs(7)
    data['periodic'][1] = False
    data['pos'][:, 0] += [6, -6, -8]
    data['external_force'] = [1., -4., 2.]
    data['dt'] = .125
    data.pop('crossings')
    result = _run(launch, data)
    assert (result['pos'][:, 0, 1] < 0).all()


def test_fractional_box_seams(launch):
    data = float32_inputs(7)
    data['box_size'][:] = [1.1, 2.3, 3.7]
    data['pos'][:, 0] = np.arange(-3, 4)[:, None] * 101 * data['box_size']
    data['dt'].fill(0)
    _run(launch, data)


def test_inactive_bad_mass(launch):
    data = float32_inputs(7)
    data['valid'][:, 0] = False
    data['mass'][:, :3] = [np.nan, 0., -1.]
    data['mass'][::2, 2] = np.inf
    data['mass'][1, 1] = np.nan
    data['pos'][:, :3] = [np.nan, np.inf, -8]
    data['vel'][:, :3] = -0.
    data['smoothing_length'][:, :3] = np.nan
    data['external_force'][:, :3] = np.nan
    data['crossings'][:] = -9
    result = _run(launch, data)
    np.testing.assert_array_equal(result['bad_mass'][0], [False, True, True, False])


def test_single_self(launch):
    data = float32_inputs()
    for name, value in data.items():
        if value.ndim > 1:
            data[name] = value[:, :1]
    result = _run(launch, data)
    assert result['neighbor_valid'].all() and not result['pair'].size
    np.testing.assert_array_equal(result['force'], 0.)


def test_tail_and_open_support(launch):
    data = float32_inputs(129)
    rng = np.random.default_rng(165)
    data['pos'][:] = rng.uniform(-5, 5, data['pos'].shape)
    data['valid'][:] = rng.random(data['mass'].shape) > .15
    data['pos'][-1, :2] = [[0, 0, 0], [1.5, 0, 0]]
    data['smoothing_length'][-1, :2] = .5
    data['valid'][-1, :2] = True
    result = _run(launch, data)
    assert not result['pair_valid'][-1, 0]


@pytest.mark.simulator
def test_coincident_and_zero_step(launch):
    from neuron_sim.sph.boundary.sph_periodic_multires import kernel

    data = float32_inputs(7)
    data['pos'][:, 1] = data['pos'][:, 0] + data['box_size']
    data['dt'].fill(0)
    result = _run(launch, data, kernel.build(4, G=2))
    assert result['pair_valid'][:, 0].all()
    np.testing.assert_array_equal(result['pair_force'][:, 0], 0.)
    np.testing.assert_array_equal(result['vel'], data['vel'])
