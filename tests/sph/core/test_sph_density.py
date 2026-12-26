"""Exact same-precision checks of SPH density against scalar all-pairs Poly6, then the kernel against the reference.

The kernel cases hold independent Poly6 examples and float32 neighborhood checks against the reference; the
compiled cases compare compiled kernel batches with the reference on each rounded frame.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_density import reference as sph_density
from neuron_sim.sph.core.sph_density import reference as numpy_ref


def _reference(pos, mass, valid, radius):
    scalar = pos.dtype.type
    radius = scalar(radius)
    limit = radius * radius
    peak = scalar(315 / (64 * math.pi)) / (radius * limit)
    nenv, count = valid.shape
    ids = np.full((nenv, count, count), -1, dtype=np.int32)
    density = np.zeros_like(mass)
    for env in range(nenv):
        for target in range(count):
            if not valid[env, target]:
                continue
            terms = []
            for source in range(count):
                if not valid[env, source]:
                    continue
                squared = scalar(0)
                for axis in range(3):
                    diff = pos[env, source, axis] - pos[env, target, axis]
                    squared += diff * diff
                if squared >= limit:
                    continue
                ids[env, target, source] = source
                base = scalar(1) - squared / limit
                kernel = (base * base * base) * peak
                terms.append(mass[env, source] * kernel)
            density[env, target] = sum(sorted(terms), scalar(0))
    return ids, ids >= 0, density


def _compare(actual, expected):
    for result, reference in zip(actual, expected, strict=True):
        assert_array_equal(result, reference, strict=True)


def _reference_check(pos, mass, valid, radius):
    expected = _reference(pos, mass, valid, radius)
    actual = sph_density.run(pos, mass, valid, radius)
    _compare(actual, expected)
    return actual


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_isolated(dtype):
    _, _, density = _reference_check(np.zeros((1, 1, 3), dtype), np.array([[4]], dtype), np.ones((1, 1), bool), 2)
    assert density[0, 0] == dtype(315 / (128 * math.pi))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('distance', [0, 0.5, 1, 1.25])
def test_reference_unequal_pair(dtype, distance):
    pos = np.array([[[0, 0, 0], [0, 0, distance]]], dtype)
    _, active, density = _reference_check(pos, np.array([[1, 2]], dtype), np.ones((1, 2), bool), 1)
    assert active[0, 0, 1] == (distance < 1)
    peak = dtype(315 / (64 * math.pi))
    other = peak * dtype(max(0, 1 - distance**2) ** 3)
    assert_array_equal(density[0], [peak + 2 * other, 2 * peak + other])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_rounded_support(dtype):
    pos = np.zeros((1, 5, 3), dtype)
    pos[0, :, 0] = [0, np.nextafter(dtype(1), dtype(0)), 1, np.nextafter(dtype(1), dtype(2)), 1 - 2**-26]
    _, active, _ = _reference_check(pos, np.ones((1, 5), dtype), np.ones((1, 5), bool), 1)
    assert_array_equal(active[0, 0], [True, True, False, False, dtype == np.float64])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [0, 3])
def test_empty_or_masked(dtype, count):
    valid = np.zeros((2, count), bool)
    valid[0, ::2] = True
    pos = np.zeros((2, count, 3), dtype)
    mass = np.ones(valid.shape, dtype)
    pos[~valid] = np.nan
    mass[~valid] = np.nan
    _, _, density = _reference_check(pos, mass, valid, 0.75)
    assert_array_equal(density[~valid], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rebuild_each_frame(dtype):
    pos = np.zeros((1, 2, 3), dtype)
    for distance in (0.25, 1.5, 0.5):
        pos[0, 1, 1] = distance
        _reference_check(pos, np.array([[2, 5]], dtype), np.ones((1, 2), bool), 1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_overlapping_environments(dtype, nenv):
    pos = np.zeros((nenv, 3, 3), dtype)
    pos[:, :, 0] = [0, 0.25, 0.5]
    mass = np.ones((nenv, 3), dtype)
    valid = np.ones_like(mass, bool)
    before = _reference_check(pos, mass, valid, 1)
    pos[-1, 0, 2] = 2
    mass[-1, 1] = 7
    valid[-1, 2] = False
    after = _reference_check(pos, mass, valid, 1)
    for old, new in zip(before, after, strict=True):
        assert_array_equal(old[:-1], new[:-1])
        assert not np.array_equal(old[-1], new[-1])
    reversed_batch = _reference_check(pos[::-1], mass[::-1], valid[::-1], 1)
    _compare(reversed_batch, tuple(field[::-1] for field in after))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cloud_relabel_and_rigid_motion(dtype):
    rng = np.random.default_rng(1002)
    pos = rng.integers(-32, 33, size=(7, 19, 3)).astype(dtype) / 32
    mass = rng.uniform(0.25, 4, size=pos.shape[:2]).astype(dtype)
    valid = rng.random(mass.shape) > 0.2
    original = _reference_check(pos, mass, valid, 1.125)
    rotation = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype)
    for moved in (pos + np.array([4, -3, 2], dtype), pos @ rotation):
        _compare(_reference_check(moved, mass, valid, 1.125), original)
    order = rng.permutation(pos.shape[1])
    ids, active, density = _reference_check(pos[:, order], mass[:, order], valid[:, order], 1.125)
    undo = np.argsort(order)
    mapped = np.where(active, order[ids], -1).astype(np.int32)
    _compare((mapped[:, undo][:, :, undo], active[:, undo][:, :, undo], density[:, undo]), original)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('fault', ['missing_self', 'outside_support', 'other_env'])
def test_reject_wrong_density(dtype, fault):
    pos = np.zeros((2, 2, 3), dtype)
    pos[:, 1, 0] = 2
    mass = np.array([[1, 2], [3, 4]], dtype)
    valid = np.ones_like(mass, bool)
    expected = _reference(pos, mass, valid, 1)
    ids, active, density = sph_density.run(pos, mass, valid, 1)
    _compare((ids, active, density), expected)
    if fault == 'missing_self':
        density[0, 0] = 0
    elif fault == 'outside_support':
        density[0, 0] += density[0, 1]
    else:
        density[0, 0] += density[1, 0]
    with pytest.raises(AssertionError):
        _compare((ids, active, density), expected)


def _kernel_check(pos, mass, valid, radius, *, group=1):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    expected = numpy_ref.run(pos, mass, valid, radius)
    actual = sph_density.run(pos, mass, valid, radius, G=group)
    for field, reference in zip(actual, expected, strict=True):
        assert_array_equal(field, reference, strict=True)
    assert np.isfinite(actual[2]).all()
    assert (actual[2] >= 0).all()
    return actual


@pytest.mark.simulator
def test_kernel_single_particle():
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    ids, flags, density = sph_density.run(np.zeros((1, 1, 3), np.float32), [[4]], [[True]], 2)
    assert_array_equal(ids, np.array([[[0]]], np.int32), strict=True)
    assert_array_equal(flags, np.array([[[True]]]), strict=True)
    assert_array_equal(density, np.array([[315 / (128 * math.pi)]], np.float32), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('distance', [0, 0.5, 1, 1.25])
def test_kernel_unequal_pair(distance):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    pos = np.array([[[0, 0, 0], [0, 0, distance]]], np.float32)
    ids, flags, density = sph_density.run(pos, [[1, 2]], [[True, True]], 1)
    inside = distance < 1
    assert_array_equal(flags[0], [[True, inside], [inside, True]])
    assert_array_equal(ids[0], [[0, 1 if inside else -1], [0 if inside else -1, 1]])
    peak = np.float32(315 / (64 * math.pi))
    cross = peak * np.float32(max(0, 1 - distance**2)**3)
    assert_array_equal(density[0], [peak + 2 * cross, 2 * peak + cross])


@pytest.mark.simulator
@pytest.mark.parametrize('radius', [1., 0.9, 1.125])
def test_kernel_rounded_support(radius):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    rounded = np.float32(radius)
    pos = np.zeros((1, 5, 3), np.float32)
    pos[0, :, 0] = [0, np.nextafter(rounded, np.float32(0)), radius,
                    np.nextafter(rounded, np.float32(2)), radius - 2**-28]
    mass = np.ones((1, 5), np.float32)
    valid = np.ones_like(mass, bool)
    ids, flags, density = sph_density.run(pos, mass, valid, radius)
    expected = numpy_ref.run(pos, mass, valid, rounded)
    assert_array_equal(ids, expected[0], strict=True)
    assert_array_equal(flags, expected[1], strict=True)
    assert_array_equal(flags[0, 0], pos[0, :, 0]**2 < rounded * rounded)
    assert np.isfinite(density).all() and (density > 0).all()
    assert_array_equal(sph_density.run(pos, mass * 2, valid, radius)[2], density * 2)


@pytest.mark.simulator
def test_last_interior_contribution_without_self_mass():
    pos = np.zeros((1, 3, 3), np.float32)
    pos[0, 1, 0] = np.nextafter(np.float32(2), np.float32(0))
    pos[0, 2, 0] = 2
    _, flags, density = _kernel_check(pos, [[0, 1, 8]], [[True, True, True]], 2)
    assert_array_equal(flags[0, 0], [True, True, False])
    assert density[0, 0] > 0


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('change', ['mass', 'position'])
def test_neighbor_isolation(nenv, change, monkeypatch, record_property):
    import nki

    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    pos = np.zeros((nenv, 4, 3), np.float32)
    pos[:, 1] = [0.25, -0.25, 0.5]
    pos[:, 2, 1] = 0.5
    pos[:, 3, 2] = 3
    mass = np.ones((nenv, 4), np.float32)
    mass[:, 0] = np.arange(1, nenv + 1)
    valid = np.ones_like(mass, bool)
    launches = []
    simulate = nki.simulate

    def trace(function):
        launch = simulate(function)

        def invoke(*inputs):
            launches.append(tuple(field.shape for field in inputs))
            return launch(*inputs)

        return invoke

    monkeypatch.setattr(nki, 'simulate', trace)
    before = _kernel_check(pos, mass, valid, 1)
    if change == 'mass':
        mass[-1, 1] = 7
    else:
        pos[-1, 1, 0] = 2
    after = _kernel_check(pos, mass, valid, 1)
    for old, new in zip(before, after, strict=True):
        assert_array_equal(old[:-1], new[:-1])
    if change == 'mass':
        assert after[2][-1, 0] > before[2][-1, 0]
        assert_array_equal(before[0], after[0])
    else:
        assert after[2][-1, 0] < before[2][-1, 0]
        assert before[1][-1, 0, 1] and not after[1][-1, 0, 1]
    assert before[2][-1, 3] == after[2][-1, 3]
    kernel = sph_density.build(count=4)
    assert launches == [kernel.shapes] * (2 * math.ceil(nenv / 128))
    assert kernel.instructions['DMA'] == 7 and kernel.instructions['Vector'] > 0
    assert 0 < kernel.sbuf_peak <= CAPACITY
    record_property('launches', len(launches))
    record_property('instructions_per_batch', str(kernel.instructions))
    record_property('sbuf_bytes_per_partition', kernel.sbuf_peak)


@pytest.mark.simulator
def test_masked_nan_and_zero_mass():
    valid = np.array([[True, False, True], [False, False, False]])
    pos = np.zeros((2, 3, 3), np.float32)
    mass = np.array([[0, 1, 4], [1, 2, 3]], np.float32)
    pos[~valid] = np.nan
    mass[~valid] = np.nan
    _, flags, density = _kernel_check(pos, mass, valid, 2)
    assert flags[0, 0, 0] and density[0, 0] == density[0, 2] > 0
    assert_array_equal(density[~valid], 0)


@pytest.mark.simulator
def test_cloud_relabel_and_mass_linearity():
    rng = np.random.default_rng(101)
    pos = rng.integers(-16, 17, (7, 19, 3)).astype(np.float32) / 32
    mass = rng.uniform(0.25, 4, pos.shape[:2]).astype(np.float32)
    valid = rng.random(mass.shape) > 0.2
    _, _, density = _kernel_check(pos, mass, valid, 1, group=2)
    order = rng.permutation(mass.shape[1])
    moved = _kernel_check(pos[:, order], mass[:, order] * 4, valid[:, order], 1, group=2)
    assert_array_equal(moved[2], density[:, order] * 4)


@pytest.mark.simulator
@pytest.mark.parametrize('shape', [(0, 2), (7, 0)])
def test_empty(shape):
    _kernel_check(np.zeros((*shape, 3), np.float32), np.ones(shape, np.float32), np.ones(shape, bool), 1)


@pytest.mark.simulator
def test_capacity_rejected_before_launch():
    from neuron_sim.runtime.conv import CapacityError
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    with pytest.raises(CapacityError):
        sph_density.build(count=256)


@pytest.fixture
def compiler(monkeypatch):
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    return compiled.fresh()


def _frame(compiler, folder, kernel, pos, mass, valid, radius):
    nenv, count = mass.shape
    radius = np.float32(radius)
    data = SimpleNamespace(nenv=nenv, pos=np.asarray(pos, np.float32), mass=np.asarray(mass, np.float32),
                           valid=valid, smoothing_length=np.full(nenv, radius))
    ids, flags, density = numpy_ref.run(data.pos, data.mass, valid, radius)
    reference = ids, flags.astype(np.int32), density[..., None]
    results = []
    for start, args in zip(range(0, nenv, 128), kernel.batches(data), strict=True):
        artifacts = folder / f'batch-{start // 128}'
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                             simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        size = min(128, nenv - start)
        for name, output, expected in zip(kernel.writes, outputs, reference, strict=True):
            assert output.shape == (128, 1, *expected.shape[1:])
            assert_array_equal(output[:size, 0], expected[start:start + size], strict=True, err_msg=name)
        results.append(tuple(output[:size, 0] for output in outputs))
    neighbors, active, rho = (np.concatenate(parts) for parts in zip(*results, strict=True))
    assert np.isfinite(rho).all() and (rho >= 0).all()
    return neighbors, active.astype(bool), rho.reshape(nenv, count)


@pytest.mark.compiled
def test_compiled_single_particle(compiler, tmp_path):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    pos = np.zeros((1, 1, 3), np.float32)
    mass = np.array([[4]], np.float32)
    _, flags, density = _frame(compiler, tmp_path, sph_density.build(count=1), pos, mass, mass > 0, 2)
    assert flags.item() and density.item() == np.float32(315 / (128 * np.pi))


@pytest.mark.compiled
@pytest.mark.parametrize('distance', [0., .5])
def test_source_mass(compiler, tmp_path, distance):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    kernel = sph_density.build(count=2)
    pos = np.array([[[0, 0, 0], [0, distance, 0]]], np.float32)
    valid = np.ones((1, 2), bool)
    mass = np.array([[1, 3]], np.float32)
    before = _frame(compiler, tmp_path / 'before', kernel, pos, mass, valid, 1)
    mass[0, 1] = 8
    after = _frame(compiler, tmp_path / 'after', kernel, pos, mass, valid, 1)
    assert_array_equal(before[0], after[0])
    assert after[2][0, 0] > before[2][0, 0]
    if distance == 0:
        assert after[2][0, 0] == after[2][0, 1]
    else:
        assert after[2][0, 0] < after[2][0, 1]


@pytest.mark.compiled
@pytest.mark.parametrize('radius', [1., 2.])
def test_compiled_rounded_support(compiler, tmp_path, radius):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    pos = np.zeros((1, 5, 3), np.float64)
    pos[0, :, 0] = radius * np.array([0, 1 - 2**-24, 1 - 2**-28, 1, 1 + 2**-23])
    mass = np.array([[0, 1, 3, 5, 7]], np.float32)
    _, flags, density = _frame(compiler, tmp_path, sph_density.build(count=5), pos, mass,
                               np.ones_like(mass, bool), radius * (1 + 2**-28))
    assert_array_equal(flags[0, 0], [True, True, False, False, False])
    assert density[0, 0] > 0


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_neighbor_frames(compiler, tmp_path, nenv):
    from neuron_sim.sph.core.sph_density import kernel as sph_density

    kernel = sph_density.build(count=4)
    pos = np.zeros((nenv, 4, 3), np.float32)
    pos[:, 1, 2] = .75
    pos[:, 2] = [.25, -.25, 0]
    mass = np.arange(1, nenv * 4 + 1, dtype=np.float32).reshape(nenv, 4)
    valid = np.ones_like(mass, bool)
    valid[:, 3] = False
    if nenv > 1:
        valid[0, 2] = False
        valid[1] = False
    pos[:, 3] = np.nan
    mass[:, 3] = np.nan
    target_density = []
    for step, distance in enumerate((.5, 1.25, .25, 1., .5)):
        pos[-1, 1, 2] = distance
        result = _frame(compiler, tmp_path / str(step), kernel, pos, mass, valid, 1)
        ids, flags, density = result
        assert flags[-1, 0, 1] == (distance < 1)
        assert ids[-1, 0, 1] == (1 if distance < 1 else -1)
        assert_array_equal(density[~valid], 0)
        if nenv > 1:
            assert flags[-1, 0, 2] and not flags[0, 0, 2]
        if step == 0:
            initial = result
        target_density.append(density[-1, 0])
    assert target_density[2] > target_density[0] > target_density[1] == target_density[3]
    for first, last in zip(initial, result, strict=True):
        assert_array_equal(first, last, strict=True)
