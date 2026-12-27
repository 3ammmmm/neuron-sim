"""Level-one PBD gather: dynamic participation on static endpoint identities, then static endpoint ownership
and dynamic PBD frames after trn2 lowering.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance
from neuron_sim.pbd.core.pbd_gather_corrections import pbd_gather_corrections

STAR = np.array([[3, 0], [1, 3], [3, 2], [4, 3]])


def _check(pairs, mass, first, second, solvable):
    from neuron_sim.runtime import executor

    from neuron_sim.pbd.core import pbd_correction_gather as kernel

    inputs = pairs, mass, first, second, solvable
    snapshots = [value.copy() for value in inputs]
    expected, counts = pbd_gather_corrections(*inputs)
    with patch.object(executor, 'launch', wraps=executor.launch) as launched:
        total, count = kernel.pbd_correction_gather(*inputs)
    assert launched.call_count == (len(mass) + 127) // 128
    for value, before in zip(inputs, snapshots, strict=True):
        np.testing.assert_array_equal(value, before, strict=True)
    np.testing.assert_array_equal(count, counts, strict=True)
    np.testing.assert_array_equal(total[counts == 0], 0)
    np.testing.assert_array_equal(total, expected, strict=True)
    return total, count


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('pairs', [STAR[:1], np.array([[4, 0], [0, 2], [2, 1]]), STAR,
                                   np.array([[4, 1], [4, 1], [1, 4]]), STAR[:0]],
                         ids=['single', 'chain', 'star', 'repeated', 'empty'])
def test_ownership(nenv, pairs):
    rng = np.random.default_rng(104)
    first, second = rng.standard_normal((2, nenv, len(pairs), 3), dtype=np.float32)
    mass = rng.choice(np.array([0.25, 1, 3], np.float32), (nenv, 6))
    mass[1::3, 3] = 0
    solvable = np.ones((nenv, len(pairs)), bool)
    solvable[2::3, ::2] = False
    first[~solvable] = np.nan
    second[~solvable] = np.inf
    forward = _check(pairs, mass, first, second, solvable)
    reverse = _check(pairs[:, ::-1], mass, second, first, solvable)
    for original, swapped in zip(forward, reverse, strict=True):
        np.testing.assert_array_equal(original, swapped, strict=True)


@pytest.mark.simulator
def test_order_cancellation_and_zero_contribution():
    first = np.array([[[2**26, 4, -7], [1, 3, 5], [-2**26, -4, 7], [0, 0, 0]]], np.float32)
    second = np.array([[[2, -5, 9], [1, -2, 3], [-8, 4, 6], [0, 2, -3]]], np.float32)
    total, count = _check(STAR, np.ones((1, 6), np.float32), first, second, np.ones((1, 4), bool))
    np.testing.assert_array_equal(count[0], [1, 1, 1, 4, 1, 0])
    np.testing.assert_array_equal(total[0], [[2, -5, 9], [1, 3, 5], [-8, 4, 6], [0, 0, 0], [0, 0, 0], [0, 0, 0]])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_distance_outputs(nenv):
    rng = np.random.default_rng(1004)
    position = rng.standard_normal((nenv, 6, 3), dtype=np.float32)
    mass = rng.integers(0, 4, (nenv, 6)).astype(np.float32)
    position[::2, 0] = position[::2, 3]
    rest = rng.random((nenv, 4), dtype=np.float32)
    valid = rng.random((nenv, 4)) > 0.25
    _check(STAR, mass, *pbd_distance(STAR, position, mass, rest, valid))


@pytest.mark.simulator
def test_reuse_and_last_environment():
    from neuron_sim.pbd.core import pbd_correction_gather as kernel

    leaf = kernel.build((6, STAR))
    assert leaf.reads == ('invmass', 'first', 'second', 'solvable') and leaf.writes == ('total', 'count')
    assert leaf.instructions['DMA'] == 6 and leaf.instructions['Vector'] > 0
    assert 0 < leaf.sbuf_peak <= kernel.conv.CAPACITY
    mass = np.ones((129, 6), np.float32)
    solvable = np.ones((129, 4), bool)
    first = np.zeros((129, 4, 3), np.float32)
    second = np.zeros_like(first)
    with patch.object(kernel, 'build', return_value=leaf):
        base, hits = _check(STAR, mass, first, second, solvable)
        second[-1, 1] = [2, -7, 11]
        first[-1, 1] = [-1, 5, 9]
        changed, _ = _check(STAR, mass, first, second, solvable)
        np.testing.assert_array_equal(changed[:-1], base[:-1])
        np.testing.assert_array_equal(changed[-1, 3], [2, -7, 11])
        solvable[-1, 1] = False
        disabled, count = _check(STAR, mass, first, second, solvable)
        np.testing.assert_array_equal(disabled, base)
        np.testing.assert_array_equal(hits[-1] - count[-1], [0, 1, 0, 1, 0, 0])
        solvable[-1, 1] = True
        mass[-1, 3] = 0
        second[-1, 1] = [np.nan, np.inf, -np.inf]
        first[-1, 1] = [np.inf, -np.inf, np.nan]
        fixed, count = _check(STAR, mass, first, second, solvable)
        np.testing.assert_array_equal(fixed[-1, 3], 0)
        assert count[-1, 3] == 0 and count[-1, 1] == 1


CHAIN = np.array([[0, 3], [3, 2], [2, 1], [1, 4]])
COMPILED_STAR = np.array([[0, 3], [3, 2], [1, 3], [3, 4]])


@pytest.fixture(params=[1, 7, 129])
def frame(request):
    nenv = request.param
    first, second = np.random.default_rng(204).standard_normal((2, nenv, 4, 3), dtype=np.float32)
    mass = np.tile(np.array([1, 2, 0.5, 3, 0, 1], np.float32), (nenv, 1))
    solvable = np.ones((nenv, 4), bool)
    solvable[1::3, 2] = False
    return SimpleNamespace(nenv=nenv, invmass=mass, first=first, second=second, solvable=solvable)


def _compiled_check(total, count, expected, hits, label):
    np.testing.assert_array_equal(count, hits, strict=True)
    np.testing.assert_array_equal(total[hits == 0], 0)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(total), finite)
    np.testing.assert_array_equal(total[~finite], expected[~finite], strict=True)
    target = expected[finite].astype(np.float64)
    scaled = np.zeros(expected.shape, np.float64)
    scaled[finite] = np.abs(total[finite] - target) / (1 + np.abs(target))
    env, particle, axis = np.unravel_index(scaled.argmax(), scaled.shape)
    report = (f'{label} E={len(total)} max_scaled={scaled.max():.10g} '
              f'env={env} particle={particle} axis={axis}')
    assert scaled.max() <= 16 * np.finfo(np.float32).eps, report


@pytest.fixture
def run(frame, monkeypatch, tmp_path):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    from neuron_sim.pbd.core import pbd_correction_gather as gather
    from tests.support.compiled import compile_trn2

    def execute(kernel, pairs, label):
        expected, hits = pbd_gather_corrections(pairs, frame.invmass, frame.first, frame.second, frame.solvable)
        assert kernel.reads == ('invmass', 'first', 'second', 'solvable')
        assert kernel.writes == ('total', 'count') and kernel.G == 1
        assert 0 < kernel.sbuf_peak <= gather.conv.CAPACITY
        fields = frame.invmass[..., None], frame.first, frame.second, frame.solvable[..., None].astype(np.int32)
        batches = []
        for index, args in enumerate(kernel.batches(frame)):
            rows = np.arange(128) + 128 * index
            rows[rows >= frame.nenv] = 0
            for arg, field in zip(args, fields, strict=True):
                np.testing.assert_array_equal(arg, field[rows, None], strict=True)
            folder = tmp_path / f'{label}-{index}'
            folder.mkdir()
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            total, count = outputs
            assert total.shape == (128, 1, 6, 3) and total.dtype == np.float32
            assert count.shape == (128, 1, 6, 1) and count.dtype == np.int32
            batches.append((total[:, 0], count[:, 0, :, 0]))
        assert len(batches) == (frame.nenv + 127) // 128
        actual = tuple(np.concatenate(parts)[:frame.nenv] for parts in zip(*batches, strict=True))
        _compiled_check(*actual, expected, hits, label)
        return actual

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize('pairs', [CHAIN, COMPILED_STAR], ids=['chain', 'star'])
def test_last_edge_frames(frame, run, pairs):
    from neuron_sim.pbd.core import pbd_correction_gather as gather

    kernel = gather.build((6, pairs))
    baseline = run(kernel, pairs, 'initial')
    frame.solvable[-1, 0] = False
    disabled = run(kernel, pairs, 'disabled')
    frame.first[-1, 0] = [np.inf, np.nan, -np.inf]
    frame.second[-1, 0] = np.nan
    masked = run(kernel, pairs, 'masked')
    for before, after in zip(disabled, masked, strict=True):
        np.testing.assert_array_equal(after, before)
    frame.first[-1, 0] = [2, -5, 7]
    frame.second[-1, 0] = [-1, 3, 4]
    frame.solvable[-1, 0] = True
    restored = run(kernel, pairs, 'restored')
    frame.first[-1, 0] = frame.second[-1, 0] = 0
    zero = run(kernel, pairs, 'zero')
    np.testing.assert_array_equal(zero[0], disabled[0])
    np.testing.assert_array_equal(zero[1], baseline[1])
    unchanged = np.ones_like(frame.invmass, bool)
    unchanged[-1, pairs[0]] = False
    for result in (disabled, restored, zero):
        for original, current in zip(baseline, result, strict=True):
            np.testing.assert_array_equal(current[unchanged], original[unchanged])
    np.testing.assert_array_equal(baseline[1][-1] - disabled[1][-1], [1, 0, 0, 1, 0, 0])


@pytest.mark.compiled
def test_rebuild_same_shape(frame, run):
    from neuron_sim.pbd.core import pbd_correction_gather as gather

    frame.first[-1, 0] = [np.nan, np.inf, -np.inf]
    original = gather.build((6, COMPILED_STAR))
    before = run(original, COMPILED_STAR, 'star')
    rebound = np.array([[5, 2], [2, 3], [1, 2], [2, 4]])
    changed = run(gather.build((6, rebound)), rebound, 'rebound')
    assert not np.array_equal(before[1], changed[1])
    again = run(original, COMPILED_STAR, 'original')
    for prior, current in zip(before, again, strict=True):
        np.testing.assert_array_equal(current, prior)
