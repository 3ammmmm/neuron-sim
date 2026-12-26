"""Check both physical execution paths against the float32 NumPy spatial-load reference.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_spatial_load.reference import mpm_spatial_load


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def reference_scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        position=batch([[-1, 0, 0], [0, .5, -.25], [.5, 0, .5], [2, 0, 0]]),
        mass=batch([2, .5, 3, 4]), material=batch([0, 1, 0, 2], int),
        particle_valid=np.ones((count, 4), bool),
        node_index=batch([[0, 1, 1], [1, 2, 3], [3, 0, 2], [2, 1, 3]], int),
        weight=batch([[.5, .25, .25], [.125, .5, .375], [.25, .5, .25], [.25, .25, .5]]),
        neighbor_valid=np.ones((count, 4, 3), bool),
        momentum=batch([[1, -2, 3], [-1, 0, 1], [0, 2, 0], [4, 1, 2], [-0., 1, 0]]),
        center=batch([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        half_extent=batch([[1, .5, 1], [1, 1, 1], [.75, 1, 1]]),
        region_velocity=batch([[0, 0, 0], [-1, 0, 0], [2, 0, 0]]),
        acceleration=batch([[1, -2, 3], [2, 1, -1], [-3, 0, 1]]),
        gradient=batch([[[0, 0, 0]] * 3, [[1, 2, 3], [0, -2, 1], [4, 1, 0]], [[1, 0, 2]] * 3]),
        region_material=batch([-1, 0, 1], int), enabled=np.ones((count, 3), bool),
        time=dtype(.5), dt=dtype(.125),
    )


def integrate(data):
    initial = data['momentum'].astype(float)
    force = np.zeros_like(data['position'], dtype=float)
    grid = np.zeros_like(initial)
    reaction = np.zeros_like(data['center'], dtype=float)
    total = np.zeros((len(initial), 3))
    step = float(data['dt'])
    for env, particle in np.ndindex(data['mass'].shape):
        mass = float(data['mass'][env, particle])
        if not data['particle_valid'][env, particle] or mass <= 0:
            continue
        stencil = np.zeros(initial.shape[1])
        for slot, weight in enumerate(data['weight'][env, particle]):
            if data['neighbor_valid'][env, particle, slot] and weight > 0:
                stencil[data['node_index'][env, particle, slot]] += float(weight)
        if not stencil.any():
            continue
        point = data['position'][env, particle].astype(float)
        for region, target in enumerate(data['region_material'][env]):
            if not data['enabled'][env, region] or target not in (-1, data['material'][env, particle]):
                continue
            origin = data['center'][env, region].astype(float)
            origin += float(data['time']) * data['region_velocity'][env, region].astype(float)
            radius = data['half_extent'][env, region]
            if any(point < origin - radius) or any(point > origin + radius):
                continue
            field = data['acceleration'][env, region].astype(float)
            for axis in range(3):
                for coord in range(3):
                    slope = float(data['gradient'][env, region, axis, coord])
                    field[axis] += slope * (point[coord] - origin[coord])
            force[env, particle] += mass * field
            total[env] += (step * mass * stencil.sum()) * field
            for node, fraction in enumerate(stencil):
                term = fraction * mass * field
                grid[env, node] += term
                reaction[env, region] -= step * term
    return (force, grid, step * grid, initial + step * grid, reaction), total


def exact(data):
    expected, total = integrate(data)
    initial = data['momentum'].copy()
    actual = mpm_spatial_load(**data)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference.astype(initial.dtype), strict=True)
    _, _, impulse, updated, reaction = actual
    np.testing.assert_array_equal(data['momentum'], initial)
    np.testing.assert_array_equal(impulse.sum(axis=1), total)
    np.testing.assert_array_equal((updated - initial).sum(axis=1), total)
    np.testing.assert_array_equal(-reaction.sum(axis=1), total)
    np.testing.assert_array_equal(updated[:, -1].view('u1'), initial[:, -1].view('u1'))
    return actual


def test_constant_shared_nodes(dtype):
    data = reference_scene(dtype)
    data['enabled'][:, 1:] = False
    force, grid, impulse, *_ = exact(data)
    np.testing.assert_array_equal(force[0, 0], [2, -4, 6])
    np.testing.assert_array_equal(grid[0, 1], [1.0625, -2.125, 3.1875])
    np.testing.assert_array_equal(impulse[0, 0], [.3125, -.625, .9375])


@pytest.mark.parametrize('time', [0, .5, 1.25])
def test_moving_affine_overlap(dtype, time):
    data = reference_scene(dtype)
    data['time'] = dtype(time)
    force, grid, *_ = exact(data)
    np.testing.assert_array_equal(force.sum(axis=1), grid.sum(axis=1))


@pytest.mark.parametrize('mode', ['disabled', 'outside', 'unsupported', 'zero_dt', 'empty'])
def test_reference_no_impulse(dtype, mode):
    data = reference_scene(dtype)
    if mode == 'disabled':
        data['enabled'][:] = False
        data['gradient'][:] = np.nan
    elif mode == 'outside':
        data['center'] += 10
    elif mode == 'unsupported':
        data['neighbor_valid'][:] = False
        data['node_index'][:] = -1
    elif mode == 'zero_dt':
        data['dt'] = dtype(0)
    else:
        fields = ('center', 'half_extent', 'region_velocity', 'acceleration', 'gradient', 'region_material', 'enabled')
        for name in fields:
            data[name] = data[name][:, :0]
    force, grid, *_ = exact(data)
    assert force.any() == grid.any() == (mode == 'zero_dt')


def test_opposing_regions_keep_reactions(dtype):
    data = reference_scene(dtype)
    data['enabled'][:, 2] = False
    data['center'][:] = 0
    data['region_velocity'][:] = 0
    data['region_material'][:] = 0
    data['gradient'][:] = 0
    data['acceleration'][:, 1] = -data['acceleration'][:, 0]
    force, grid, _, _, reaction = exact(data)
    assert not force.any() and not grid.any()
    assert reaction.any()
    np.testing.assert_array_equal(reaction[:, 0], -reaction[:, 1])


def test_invalid_material(dtype):
    data = reference_scene(dtype)
    data['material'][0, 1] = -1
    with pytest.raises(IndexError, match='material'):
        mpm_spatial_load(**data)


def test_partial_support_and_padding(dtype):
    data = reference_scene(dtype)
    data['particle_valid'][0, 0] = False
    data['position'][0, 0] = np.nan
    data['material'][0, 0] = -1
    data['mass'][0, 2] = 0
    data['neighbor_valid'][0, 1, 0] = False
    data['weight'][0, 1, 1] = -1
    data['node_index'][0, 1, :2] = -1
    force, grid, *_ = exact(data)
    np.testing.assert_array_equal(grid[0, 3], .375 * force[0, 1])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_independent_environments(dtype, count):
    data = reference_scene(dtype, count)
    data['mass'][:, 1] += np.arange(count) / 8
    data['enabled'][::3, 1] = False
    data['material'][1::2, 2] = 1
    data['center'][-1, 2] = [-1, .5, -.25]
    exact(data)


@pytest.mark.parametrize('node', [-1, 5])
def test_bad_active_node(dtype, node):
    data = reference_scene(dtype)
    data['node_index'][0, 0, 0] = node
    with pytest.raises(IndexError, match='node'):
        mpm_spatial_load(**data)


def test_float32_error_bound():
    rng = np.random.default_rng(28)
    data = reference_scene(np.float32, 129)
    for name in ('position', 'center', 'gradient', 'acceleration', 'region_velocity', 'momentum'):
        data[name] += rng.uniform(-.2, .2, data[name].shape).astype(np.float32)
    data['mass'] *= rng.uniform(.5, 1.5, data['mass'].shape).astype(np.float32)
    data['dt'] = np.float32(.037)
    expected, total = integrate(data)
    actual = mpm_spatial_load(**data)
    ratios = []

    def check(result, reference, scale):
        error = np.abs(result.astype(float) - reference)
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratios.append(np.max(error / bound))
        assert np.all(error <= bound)

    for result, reference in zip(actual, expected, strict=True):
        assert result.dtype == np.float32
        check(result, reference, np.abs(reference))
    initial = data['momentum'].astype(float)
    delta = actual[3].astype(float) - initial
    check(delta.sum(axis=1), total, (np.abs(expected[3]) + np.abs(initial)).sum(axis=1))
    check(-actual[4].sum(axis=1, dtype=float), total, np.abs(expected[4]).sum(axis=1))


def kernel_scene(count):
    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], count, axis=0)

    return dict(
        position=batch([[-1, 0, 0], [.25, .5, -.25], [.5, 0, .5], [2, 0, 0], [0, -.5, 0], [0, 0, 0]]),
        mass=batch([2, .5, 3, 4, 1.25, .25]), material=batch([0, 1, 0, 2, 1, 2], np.int32),
        particle_valid=np.ones((count, 6), bool),
        node_index=batch([[0, 1, 1], [1, 2, 3], [3, 0, 2], [2, 1, 3], [1, 1, 1], [0, 2, 1]], np.int32),
        weight=batch([[.5, .25, .25], [.125, .5, .375], [.25, .5, .25], [.25, .25, .5], [.5, .5, .25], [1, 2, 0]]),
        neighbor_valid=np.ones((count, 6, 3), bool),
        momentum=batch([[1, -2, 3], [-1, 0, 1], [0, 2, 0], [4, 1, 2], [-0., 1, 0]]),
        center=batch([[0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
        half_extent=batch([[1, .5, 1], [1, 1, 1], [.75, 1, 1]]),
        region_velocity=batch([[0, 0, 0], [-1, 0, 0], [2, 0, 0]]),
        acceleration=batch([[1, -2, 3], [2, 1, -1], [-3, 0, 1]]),
        gradient=batch([[[0, 0, 0]] * 3, [[1, 2, 3], [0, -2, 1], [4, 1, 0]], [[1, 0, 2]] * 3]),
        region_material=batch([-1, 0, 1], np.int32), enabled=np.ones((count, 3), bool),
        time=np.float32(.5), dt=np.float32(.125),
    )


@pytest.fixture(scope='module')
def program():
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.mpm.domain.mpm_spatial_load.kernel import build

    kernel = build(nparticle=6, nneighbor=3, nnode=5, nregion=3)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 22
    return kernel


def compare(actual, reference, data):
    from neuron_sim.mpm.domain.mpm_spatial_load.kernel import BINDING

    ratios = []
    for name, result, expected in zip(BINDING.writes, actual, reference, strict=True):
        assert result.shape == expected.shape and result.dtype == expected.dtype == np.float32
        assert np.isfinite(result).all()
        error = abs(result.astype(float) - expected)
        bound = 16 * np.finfo(np.float32).eps * (abs(expected.astype(float)) + 1)
        ratios.append((np.max(error / bound), name, np.unravel_index(np.argmax(error / bound), error.shape)[0]))
        assert np.all(error <= bound), ratios[-1]
        np.testing.assert_array_equal(result[expected == 0], 0.)
    untouched = reference[2] == 0
    np.testing.assert_array_equal(actual[3][untouched].view(np.uint32), data['momentum'][untouched].view(np.uint32))
    residual = actual[2].sum(1, dtype=float) + actual[4].sum(1, dtype=float)
    scale = abs(reference[2]).sum(1, dtype=float) + abs(reference[4]).sum(1, dtype=float)
    ratio = abs(residual) / (16 * np.finfo(np.float32).eps * (scale + 1))
    assert np.all(ratio <= 1)
    ratios.append((ratio.max(), 'balance', np.unravel_index(ratio.argmax(), ratio.shape)[0]))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, program, tmp_path, monkeypatch):
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.compiled import compile_trn2

    def check(data, frame=0):
        count = len(data['mass'])
        reference = mpm_spatial_load(**data)
        inputs = dict(data, time=np.full(count, data['time']), dt=np.full(count, data['dt']))
        batches = []
        for batch, args in enumerate(program.batches(SimpleNamespace(nenv=count, **inputs))):
            if request.param == 'nki':
                outputs = program.simulate_batch(*args)
            else:
                folder = tmp_path / f'{frame}-{batch}'
                folder.mkdir()
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        assert len(batches) == (count + 127) // 128
        actual = []
        for parts in zip(*batches, strict=True):
            physical = np.concatenate(parts)[:, 0]
            np.testing.assert_array_equal(physical[count:], np.broadcast_to(physical[0], physical[count:].shape))
            actual.append(physical[:count])
        compare(actual, reference, data)
        return actual

    return check


def test_moving_closed_boxes(run):
    data = kernel_scene(1)
    first = run(data)
    np.testing.assert_array_equal(first[0][0, 0], [2, -4, 6])
    data['time'] = np.float32(1)
    data['dt'] = np.float32(.25)
    second = run(data, 1)
    assert not np.array_equal(first[0], second[0])


def test_material_isolation(run):
    data = kernel_scene(7)
    data['material'][:, :2] = [2**24, 2**24 + 1]
    data['region_material'][:, 1] = 2**24 + 1
    data['half_extent'][:] = 5
    before = run(data)
    data['acceleration'][:, 1] += [3, -2, 1]
    after = run(data, 1)
    changed = np.any(before[0] != after[0], axis=-1)
    np.testing.assert_array_equal(changed, data['material'] == 2**24 + 1)
    np.testing.assert_array_equal(before[4][:, [0, 2]], after[4][:, [0, 2]])


def test_cancelled_sources(run):
    data = kernel_scene(1)
    data['enabled'][:, 2] = False
    data['half_extent'][:] = 8
    data['region_material'][:] = -1
    data['gradient'][:] = 0
    data['acceleration'][:, 1] = -data['acceleration'][:, 0]
    force, grid, impulse, updated, reaction = run(data)
    for result in (force, grid, impulse):
        np.testing.assert_array_equal(result, 0.)
    np.testing.assert_array_equal(updated, data['momentum'])
    assert np.any(reaction[:, 0])
    np.testing.assert_array_equal(reaction[:, 0], -reaction[:, 1])


@pytest.mark.parametrize('mode', ['disabled', 'outside', 'unsupported', 'zero_dt'])
def test_kernel_no_impulse(run, mode):
    data = kernel_scene(7)
    if mode == 'disabled':
        data['enabled'][:] = False
    elif mode == 'outside':
        data['center'][:, :, 2] = -8
    elif mode == 'unsupported':
        data['neighbor_valid'][:] = False
        data['node_index'][:] = -1
    else:
        data['dt'] = np.float32(0)
    force, grid, impulse, updated, reaction = run(data)
    assert np.any(force) == (mode == 'zero_dt')
    assert np.any(grid) == (mode == 'zero_dt')
    np.testing.assert_array_equal(impulse, 0.)
    np.testing.assert_array_equal(reaction, 0.)
    np.testing.assert_array_equal(updated.view(np.uint32), data['momentum'].view(np.uint32))


def test_single_uniform_source(run):
    data = kernel_scene(1)
    data['enabled'][:, 1:] = False
    data['half_extent'][:, 0] = 2
    force, _, _, _, reaction = run(data)
    np.testing.assert_array_equal(force, data['mass'][..., None] * data['acceleration'][:, :1])
    deposited = (force * data['weight'].sum(-1, keepdims=True)).sum(1)
    np.testing.assert_array_equal(reaction[:, 0], -data['dt'] * deposited)


def test_invalid_and_partial_support(run):
    data = kernel_scene(7)
    data['particle_valid'][:, 0] = False
    data['mass'][:, 1:3] = [0, -2]
    data['neighbor_valid'][:, 3] = False
    data['weight'][:, 4] = [0, -1, .25]
    data['weight'][:, 5] = 0
    data['material'][:, :4] = -1
    data['node_index'][:, :4] = -52
    data['node_index'][:, 4, :2] = 100
    data['weight'][:, 3] = np.nan
    force, grid, *_ = run(data)
    np.testing.assert_array_equal(grid[:, 1], .25 * force[:, 4])
    assert np.any(grid)


def test_shared_repeated_slots(run):
    data = kernel_scene(7)
    data['node_index'][:] = 3
    data['weight'][:] = [.5, .25, .5]
    data['mass'][:, 1] += np.arange(7)
    force, grid, *_ = run(data)
    np.testing.assert_array_equal(grid[:, 3], 1.25 * force.sum(axis=1))


def test_tail_rebind(run):
    data = kernel_scene(129)
    data['mass'][:, 1] += np.arange(129) / 8
    data['enabled'][::3, 1] = False
    data['material'][1::2, 2] = 1
    before = run(data)
    data['node_index'][128, 1] = 4
    data['center'][128, 2] = 8
    data['momentum'][128, 2] += 7
    after = run(data, 1)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:128], new[:128])
        assert np.any(old[128] != new[128])


def test_perturbed_fields(run):
    data = kernel_scene(129)
    rng = np.random.default_rng(128)
    for name in ('position', 'center', 'gradient', 'acceleration', 'region_velocity', 'momentum'):
        data[name] += rng.uniform(-.2, .2, data[name].shape).astype(np.float32)
    data['mass'] *= rng.uniform(.5, 1.5, data['mass'].shape).astype(np.float32)
    data['dt'] = np.float32(.037)
    run(data)
