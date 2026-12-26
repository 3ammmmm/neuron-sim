"""Checks of the reference against closed-form two-particle solutions, float32 pair projections of the kernel
with independent geometric checks, and both PBD distance projections in the trn2 compiler simulation.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance

_dtypes = pytest.mark.parametrize('dtype', [np.float64, np.float32])


def _reference_check(result, first, second, solvable):
    for actual, expected in zip(result, (first, second, solvable), strict=True):
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected, strict=True)


@_dtypes
@pytest.mark.parametrize(('offset', 'rest', 'weights', 'enabled', 'first', 'second', 'solvable'), [
    ((6, 0, 0), 2, (1, 1), True, (2, 0, 0), (-2, 0, 0), True),
    ((0, -2, 0), 6, (1, 3), True, (0, 1, 0), (0, -3, 0), True),
    ((0, 0, 4), 4, (3, 1), True, (0, 0, 0), (0, 0, 0), True),
    ((6, 8, 0), 5, (3, 1), True, (2.25, 3, 0), (-0.75, -1, 0), True),
    ((0, 3, -4), 10, (0, 2), True, (0, 0, 0), (0, 3, -4), True),
    ((-3, 0, 4), 0, (2, 0), True, (-3, 0, 4), (0, 0, 0), True),
    ((0, 2, 0), 5, (0, 0), True, (0, 0, 0), (0, 0, 0), False),
    ((3, 4, 0), 1, (1, 2), False, (0, 0, 0), (0, 0, 0), False),
    ((0, 0, 0), 2, (1, 1), True, (0, 0, 0), (0, 0, 0), False),
])
def test_closed_form(dtype, offset, rest, weights, enabled, first, second, solvable):
    xpos = np.array([[[2, -1, 3], [99, 99, 99], [2, -1, 3]]], dtype=dtype)
    xpos[0, 2] += offset
    invmass = np.array([[weights[0], 9, weights[1]]], dtype=dtype)
    pairs = np.array([[0, 2], [2, 0]])
    with np.errstate(all='raise'):
        result = pbd_distance(pairs, xpos, invmass, np.full((1, 2), rest, dtype), np.full((1, 2), enabled))
    _reference_check(result, np.array([[first, second]], dtype), np.array([[second, first]], dtype),
                     np.full((1, 2), solvable))
    if solvable:
        move_first, move_second = result[0][0, 0], result[1][0, 0]
        separation = np.array(offset, dtype) + move_second - move_first
        assert separation @ separation == rest**2
        if all(weights):
            np.testing.assert_array_equal(weights[1] * move_first + weights[0] * move_second, np.zeros(3, dtype))


@_dtypes
def test_reference_near_coincidence(dtype):
    info = np.finfo(dtype)
    steps = np.array([info.smallest_subnormal, info.tiny, info.eps / 4, info.eps, 2 * info.eps], dtype)
    offsets = np.concatenate((-steps, [0], steps)).astype(dtype)
    xpos = np.zeros((len(offsets), 3, 3), dtype)
    xpos[:, 1, 0] = offsets
    xpos[:, 1, 1] = 1 + offsets
    xpos[:, 0, 1] = xpos[:, 1, 1]
    xpos[:, 2, 1] = 1
    xpos[:, 2, 0] = offsets
    gaps = np.column_stack((offsets, xpos[:, 1, 1] - 1))
    expected = np.zeros((len(offsets), 2, 3), dtype)
    expected[:, (0, 1), (0, 1)] = (gaps - np.sign(gaps)) / 2
    with np.errstate(all='raise'):
        result = pbd_distance(np.array([[0, 1], [2, 1]]), xpos, np.ones(xpos.shape[:2], dtype),
                              np.ones(gaps.shape, dtype), np.ones(gaps.shape, bool))
    _reference_check(result, expected, -expected, gaps != 0)


@_dtypes
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_rotated_environments(dtype, nenv):
    rng = np.random.default_rng(1003)
    axes = rng.normal(size=(nenv, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    xpos = np.stack((rng.normal(size=axes.shape), 2 * axes), axis=1).astype(dtype)
    invmass = np.ones((nenv, 2), dtype)
    rest = np.ones((nenv, 1), dtype)
    valid = np.ones((nenv, 1), bool)
    pairs = np.array([[0, 1]])
    xpos.flags.writeable = False
    for target in (1, 8):
        rest[-1, 0] = target
        expected = np.empty((nenv, 1, 3), dtype)
        for env, (start, end) in enumerate(xpos):
            displacement = end - start
            distance = np.hypot(np.hypot(displacement[0], displacement[1]), displacement[2])
            half_gap = (distance - rest[env, 0]) / dtype(2)
            expected[env, 0] = [half_gap * (component / distance) for component in displacement]
        result = pbd_distance(pairs, xpos, invmass, rest, valid)
        _reference_check(result, expected, -expected, np.ones_like(valid))
        if target == 1:
            baseline = result[0].copy()
    np.testing.assert_array_equal(result[0][:-1], baseline[:-1])
    assert np.any(result[0][-1] != baseline[-1])


@_dtypes
def test_reject_wrong_weights_and_fixed_motion(dtype):
    xpos = np.tile(np.array([[0, 0, 0], [6, 0, 0]], dtype), (4, 1, 1))
    invmass = np.array([[1, 3], [0, 1], [0, 0], [1, 1]], dtype)
    enabled = np.array([[True], [True], [True], [False]])
    result = pbd_distance(np.array([[0, 1]]), xpos, invmass, np.full((4, 1), 2, dtype), enabled)
    first = np.zeros((4, 1, 3), dtype)
    second = np.zeros_like(first)
    first[0, 0, 0] = 1
    second[:2, 0, 0] = [-3, -4]
    valid = np.array([[True], [True], [False], [False]])
    _reference_check(result, first, second, valid)
    swapped_first, swapped_second = result[0].copy(), result[1].copy()
    swapped_first[0], swapped_second[0] = -result[1][0], -result[0][0]
    with pytest.raises(AssertionError):
        _reference_check((swapped_first, swapped_second, valid), first, second, valid)
    moved = result[0].copy()
    moved[1, 0, 0] = 1
    with pytest.raises(AssertionError):
        _reference_check((moved, second, valid), first, second, valid)


def _run(kernel, pairs, xpos, invmass, rest, valid, *, exact_fixture=True):
    from neuron_sim.runtime.conv import CAPACITY

    data = SimpleNamespace(nenv=len(xpos), xpos=xpos, invmass=invmass, rest_length=rest, valid=valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    assert len(batches) == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.instructions['DMA'] == 7 and kernel.instructions['Vector'] > 0
    first, second, bits = [np.concatenate(parts).reshape(-1, len(pairs), width)[:data.nenv]
                           for parts, width in zip(zip(*batches, strict=True), (3, 3, 1), strict=True)]
    expected = pbd_distance(pairs, xpos, invmass, rest, valid)
    np.testing.assert_array_equal(bits[..., 0], expected[2].astype(np.int32), strict=True)
    for index, (actual, target) in enumerate(zip((first, second), expected[:2], strict=True)):
        assert actual.dtype == target.dtype == np.float32
        if exact_fixture:
            np.testing.assert_array_equal(actual, target, strict=True)
        exact = ~expected[2] | (invmass[:, pairs[:, index]] == 0)
        np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
        difference = np.zeros_like(target, dtype=np.float64)
        difference[finite] = np.abs(actual[finite].astype(np.float64) - target[finite])
        ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
        env, pair, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = (f'{data.nenv=} launches={len(batches)} {kernel.writes[index]} ratio={ratio.max():.10g} '
                   f'env={env} pair={pair} axis={"xyz"[axis]} max_abs={difference.max():.10g}')
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary
    return first, second, bits[..., 0].astype(bool)


@pytest.mark.simulator
@pytest.mark.parametrize(('offset', 'rest', 'weights', 'enabled'), [
    ((6, 0, 0), 2, (1, 1), True),
    ((0, -2, 0), 6, (1, 3), True),
    ((0, 0, 4), 4, (3, 1), True),
    ((6, 8, 0), 5, (3, 1), True),
    ((0, 3, -4), 10, (0, 2), True),
    ((-3, 0, 4), 0, (2, 0), True),
    ((0, 2, 0), 5, (0, 0), True),
    ((3, 4, 0), 1, (1, 2), False),
    ((0, 0, 0), 2, (1, 1), True),
    ((2, -3, 6), 14, (1, 1), True),
])
def test_kernel_projection(offset, rest, weights, enabled):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    pairs = np.array([[2, 0], [0, 2]])
    xpos = np.array([[[1, 2, -3], [89, 90, 91], [1, 2, -3]]], np.float32)
    xpos[0, 0] += offset
    mass = np.array([[weights[1], 7, weights[0]]], np.float32)
    first, second, bits = _run(build(pairs, 3), pairs, xpos, mass, np.full((1, 2), rest, np.float32),
                               np.full((1, 2), enabled))
    np.testing.assert_array_equal(first, second[:, ::-1])
    active = enabled and any(weights) and any(offset)
    assert np.all(bits == active)
    displacement = np.array(offset, np.float32)
    for index, move in enumerate((first[0, 0], second[0, 0])):
        if not active or not weights[index]:
            assert not move.any()
        else:
            sense = np.sign(displacement @ displacement - rest**2)
            assert np.sign(move @ displacement) == (-1)**index * sense
    if active:
        remaining = displacement + second[0, 0] - first[0, 0]
        assert remaining @ remaining == rest**2
        np.testing.assert_array_equal(weights[1] * first[0, 0], -weights[0] * second[0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_tail(nenv):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    rng = np.random.default_rng(1003)
    pairs = np.array([[0, 2], [2, 1], [1, 0], [2, 2]])
    kernel = build(pairs, 3)
    xpos = rng.integers(-20, 21, size=(nenv, 1, 3)).astype(np.float32)
    frame = np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]], np.float32)
    xpos = xpos + np.stack([rng.permutation(frame, axis=1) for _ in range(nenv)])
    mass = rng.integers(0, 2, size=(nenv, 3)).astype(np.float32)
    valid = rng.integers(0, 2, size=(nenv, 4)).astype(bool)
    rest = rng.integers(0, 9, size=valid.shape).astype(np.float32)
    mass[-1] = [3, 0, 1]
    valid[-1] = [True, False, True, True]
    rest[-1, 0] = 0
    before = _run(kernel, pairs, xpos, mass, rest, valid)
    rest[-1, 0] = 10
    after = _run(kernel, pairs, xpos, mass, rest, valid)
    np.testing.assert_array_equal(before[2], after[2])
    for old, new in zip(before[:2], after[:2], strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
        np.testing.assert_array_equal(old[-1, 1:], new[-1, 1:])
        assert old[-1, 0].any()
        np.testing.assert_array_equal(old[-1, 0], -new[-1, 0])


@pytest.mark.simulator
def test_kernel_near_coincidence():
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    info = np.finfo(np.float32)
    steps = np.array([info.smallest_subnormal, info.tiny, info.eps / 4, info.eps, 2 * info.eps], np.float32)
    offsets = np.concatenate((-steps, np.zeros(1, np.float32), steps))
    xpos = np.zeros((len(offsets), 3, 3), np.float32)
    xpos[:, 1, 2] = offsets
    xpos[:, 2, 1] = 1 + offsets
    xpos[:, 0, 1] = 1
    xpos[:, 1, 1] = 1
    pairs = np.array([[1, 0], [0, 2]])
    rest = np.ones((len(offsets), 2), np.float32)
    first, second, bits = _run(build(pairs, 3), pairs, xpos, np.ones(xpos.shape[:2], np.float32),
                               rest, np.ones(rest.shape, bool))
    np.testing.assert_array_equal(bits[:, 0], offsets != 0)
    np.testing.assert_array_equal(bits[:, 1], xpos[:, 2, 1] != 1)
    np.testing.assert_array_equal(first, -second)
    np.testing.assert_array_equal(first[:, 0, 2], (np.sign(offsets) - offsets) / 2)


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [-1, 3])
def test_invalid_endpoint(bad):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    with pytest.raises(ValueError, match='outside particle range'):
        build([[0, bad]], 3)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129, 4096])
def test_kernel_rotated_environments(nenv):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    rng = np.random.default_rng(1003)
    axes = rng.normal(size=(nenv, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    xpos = np.stack((rng.normal(size=axes.shape), 2 * axes), axis=1).astype(np.float32)
    invmass = np.ones((nenv, 2), np.float32)
    rest = np.ones((nenv, 1), np.float32)
    valid = np.ones((nenv, 1), bool)
    _run(build([[0, 1]], 2), np.array([[0, 1]]), xpos, invmass, rest, valid, exact_fixture=False)


@pytest.mark.simulator
def test_kernel_nonfinite_isolation():
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    xpos = np.zeros((7, 2, 3), np.float32)
    xpos[:, 1] = [3, 4, 0]
    xpos[1, 1, 0] = np.nan
    xpos[2, 1, 1] = np.inf
    rest = np.array([1, 1, 1, np.nan, np.inf, np.inf, 2], np.float32)[:, None]
    valid = np.ones_like(rest, bool)
    valid[5] = False
    with np.errstate(invalid='ignore'):
        _run(build([[0, 1]], 2), np.array([[0, 1]]), xpos, np.ones((7, 2), np.float32), rest, valid)


def _kernel_check(pairs, data, first, second, bits):
    with np.errstate(invalid='ignore'):
        expected = pbd_distance(pairs, data.xpos, data.invmass, data.rest_length, data.valid)
    solvable = expected[2]
    np.testing.assert_array_equal(bits, solvable.astype(np.int32), strict=True)
    for side, actual in enumerate((first, second)):
        reference = expected[side]
        stationary = ~solvable | (data.invmass[:, pairs[:, side]] == 0)
        np.testing.assert_array_equal(actual[stationary], reference[stationary])
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], reference[~finite])
        target = reference[finite].astype(np.float64)
        ratio = np.zeros(reference.shape, np.float64)
        ratio[finite] = np.abs(actual[finite] - target) / (np.abs(target) + 1)
        env, pair, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = (f'{data.nenv=} side={side} ratio={ratio.max():.12g} '
                   f'env={env} pair={pair} axis={"xyz"[axis]}')
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


@pytest.fixture
def compiled(tmp_path, monkeypatch):
    from tests.support import compiled as compiled_support

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compile_trn2 = compiled_support.namespace()['compile_trn2']

    def run(kernel, pairs, data, frame=0):
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            folder = tmp_path / f'{frame}-{index}'
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert neff and Path(neff).stat().st_size > 0
            assert outputs is not None and len(outputs) == 3
            for tile, width, dtype in zip(outputs, (3, 3, 1), (np.float32, np.float32, np.int32), strict=True):
                assert tile.shape == (128, 1, len(pairs), width) and tile.dtype == dtype
            stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
            counts = [int(cells[2]) for line in stats.splitlines()
                      if len(cells := line.split('│')) >= 3 and cells[2].strip().isdigit()]
            assert sum(counts) > 0
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        first, second, bits = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
        _kernel_check(pairs, data, first, second, bits[..., 0])
        return first, second, bits[..., 0]

    return run


def _single(xpos):
    nenv = len(xpos)
    return SimpleNamespace(nenv=nenv, xpos=xpos, invmass=np.ones((nenv, 2), np.float32),
                           rest_length=np.ones((nenv, 1), np.float32), valid=np.ones((nenv, 1), bool))


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_rotated_environments(compiled, nenv):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    rng = np.random.default_rng(1003)
    axes = rng.normal(size=(nenv, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    xpos = np.stack((rng.normal(size=axes.shape), 2 * axes), axis=1).astype(np.float32)
    pairs = np.array([[0, 1]])
    compiled(build(pairs, 2), pairs, _single(xpos))


@pytest.mark.compiled
@pytest.mark.parametrize(('offset', 'weights', 'rest', 'enabled'), [
    ((0, 3, -4), (0, 2), 10, True),
    ((-3, 0, 4), (2, 0), 0, True),
    ((0, 2, 0), (0, 0), 5, True),
    ((0, 0, 0), (1, 1), 2, True),
    ((3, 4, 0), (1, 2), 1, False),
    ((0, -2, 0), (1, 3), 6, True),
    ((0, 0, 4), (3, 1), 4, True),
])
def test_compiled_projection(compiled, offset, weights, rest, enabled):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    pairs = np.array([[0, 1]])
    data = _single(np.array([[[0, 0, 0], offset]], np.float32))
    data.invmass[:] = weights
    data.rest_length[:] = rest
    data.valid[:] = enabled
    first, second, bits = compiled(build(pairs, 2), pairs, data)
    assert bits.item() == (enabled and any(offset) and any(weights))
    if np.linalg.norm(offset) == rest:
        assert not first.any() and not second.any()


@pytest.mark.compiled
def test_compiled_nonfinite_isolation(compiled):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    pairs = np.array([[0, 1]])
    data = _single(np.zeros((7, 2, 3), np.float32))
    data.xpos[:, 1] = (3, 4, 0)
    data.xpos[5, 1, 0] = np.nan
    data.xpos[6, 1, 1] = np.inf
    data.rest_length[1:5, 0] = (np.nan, np.inf, np.nan, np.inf)
    data.valid[3:5] = False
    compiled(build(pairs, 2), pairs, data)


@pytest.mark.compiled
def test_mixed_tail_rebinding(compiled):
    from neuron_sim.pbd.core.pbd_distance.kernel import build

    pairs = np.array([[2, 0], [1, 3], [3, 1], [1, 1]])
    kernel = build(pairs, 4)
    rng = np.random.default_rng(1003)
    data = SimpleNamespace(nenv=129, xpos=rng.normal(size=(129, 4, 3)).astype(np.float32),
                           invmass=np.tile(np.array([2, 3, 0, 1], np.float32), (129, 1)),
                           rest_length=rng.uniform(0, 4, (129, 4)).astype(np.float32),
                           valid=np.ones((129, 4), bool))
    data.valid[::2, 2] = False
    data.invmass[1::3, [1, 3]] = 0
    before = compiled(kernel, pairs, data)
    data.xpos[-1, 2] += (4, -3, 2)
    data.invmass[-1, [2, 0]] = (2, 0)
    after = compiled(kernel, pairs, data, frame=1)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
        np.testing.assert_array_equal(old[-1, 1:], new[-1, 1:])
    np.testing.assert_array_equal(before[2], after[2])
    assert not before[0][-1, 0].any() and before[1][-1, 0].any()
    assert after[0][-1, 0].any() and not after[1][-1, 0].any()
