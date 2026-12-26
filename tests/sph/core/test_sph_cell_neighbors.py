"""Sparse SPH neighborhoods against independent scalar all-pairs scans, then the kernel against the reference.

The kernel cases check real device outputs against the rounded reference frame, in the NKI simulator and by
executing the lowered trn2 program on every physical batch.
"""

from itertools import combinations, count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sph.core.sph_cell_neighbors.reference import sph_cell_neighbors
from tests.support.chip_probe import resources


def _check(pos, valid, width, radius, capacity, origin=(0, 0, 0)):
    result = sph_cell_neighbors(pos, valid, origin, width, radius, capacity)
    expected = np.full((len(pos), capacity, 2), -1, dtype=np.int32)
    counts = np.zeros(len(pos), dtype=np.int64)
    radius = pos.dtype.type(radius)
    for env, mask in enumerate(valid):
        pairs = []
        for first, second in combinations(np.flatnonzero(mask), 2):
            squared = pos.dtype.type(0)
            for axis in range(3):
                diff = pos[env, first, axis] - pos[env, second, axis]
                squared += diff * diff
            if squared < radius * radius:
                pairs.append((first, second))
        counts[env] = len(pairs)
        expected[env, :len(pairs)] = np.asarray(pairs[:capacity], dtype=np.int32).reshape(-1, 2)
    assert_array_equal(result.pair, expected, strict=True)
    assert_array_equal(result.pair_valid, np.arange(capacity) < counts[:, None], strict=True)
    assert_array_equal(result.count, counts, strict=True)
    assert_array_equal(result.overflow, counts > capacity, strict=True)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_negative_cells_and_stable_order(dtype):
    pos = np.array([[[1, -1, 2], [0.9, -1, 2], [np.nan]*3, [1, -1.5, 2],
                     [1.25, -1, 2], [0.5, -1, 1.99], [1, -1, 2.5]]], dtype)
    valid = np.array([[True, True, False, True, True, True, True]])
    result = _check(pos, valid, 0.5, 0.75, 21, (1, -1, 2))
    assert_array_equal(result.cell, [[[0, 0, 0], [-1, 0, 0], [0, 0, 0], [0, -1, 0],
                                      [0, 0, 0], [-1, 0, -1], [0, 0, 1]]])
    assert_array_equal(result.particle_id, [[5, 1, 3, 0, 4, 6, -1]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_cross_cell_motion(dtype):
    pos = np.zeros((1, 3, 3), dtype)
    pos[0, :, 0] = [0.875, 0.75, 2.125]
    valid = np.ones((1, 3), bool)
    for location, cell, pairs in [(0.75, 0, [[0, 1]]), (1.125, 1, [[0, 1]]),
                                  (1.5, 1, []), (2, 2, [[1, 2]])]:
        pos[0, 1, 0] = location
        result = _check(pos, valid, 1, 0.5, 3)
        assert result.cell[0, 1, 0] == cell
        assert result.pair[result.pair_valid].tolist() == pairs


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_open_support(dtype):
    pos = np.zeros((1, 6, 3), dtype)
    pos[0, 1:4, 2] = [np.nextafter(dtype(1), dtype(0)), 1, np.nextafter(dtype(1), dtype(2))]
    pos[0, 4] = [0.75, 0.75, 0]
    pos[0, 5, 0] = 1 - 2**-26
    result = _check(pos, np.ones((1, 6), bool), 2, 1, 15)
    pairs = result.pair[result.pair_valid]
    assert pairs[pairs[:, 0] == 0, 1].tolist() == ([1, 5] if dtype == np.float64 else [1])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('capacity', [0, 1, 5, 6, 15, 18])
def test_crowded_and_truncated(dtype, capacity):
    pos = np.zeros((3, 6, 3), dtype)
    pos[:, :, 0] = [0.75, 0, 0.75, 0.125, 0.375, 0]
    valid = np.ones((3, 6), bool)
    valid[1, [1, 4]] = False
    valid[2] = False
    for width in (2, 0.25):
        result = _check(pos, valid, width, 1, capacity)
        assert_array_equal(result.count, [15, 6, 0])
        assert_array_equal(result.particle_id[2], -1)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('size', [0, 1])
def test_no_pairs(dtype, size):
    result = _check(np.zeros((7, size, 3), dtype), np.ones((7, size), bool), 1, 1, 2)
    assert result.cell.shape == (7, size, 3)
    assert result.particle_id.shape == (7, size)
    assert_array_equal(result.count, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('width', [0.25, 1.0])
def test_outermost_stencil(dtype, width):
    pos = np.zeros((1, 350, 3), dtype)
    pos[0, :, 0] = np.arange(350) * 4
    pos[0, 0] = [0.99, 0.99, 0.99]
    pos[0, 1] = [1, 1, 1.5]
    result = _check(pos, np.ones((1, 350), bool), width, 0.7, 1)
    assert_array_equal(result.pair, [[[0, 1]]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv,width', [(1, 0.01), (7, 0.4), (129, 1.5)])
def test_random_environments(dtype, nenv, width):
    rng = np.random.default_rng(9009)
    pos = rng.uniform(-1, 1, size=(nenv, 22, 3)).astype(dtype)
    valid = rng.random(pos.shape[:2]) > 0.2
    pos[~valid] = np.inf
    _check(pos, valid, width, 0.67, 231, (-0.25, 0.125, 0.5))


CASES = [*(f'crowd-{capacity}' for capacity in (0, 1, 5, 6, 15, 18)), 'negative', 'support',
         'outer', 'empty', 'invalid', 'singleton', 'motion', 'random-1', 'random-7', 'random-129']


def _scene(case):
    origin = (0., 0., 0.)
    width, radius, capacity = 1., 1., 6
    pos = np.zeros((3, 6, 3), np.float32)
    valid = np.ones(pos.shape[:2], bool)
    if case.startswith('crowd-'):
        capacity = int(case.split('-')[1])
        width = 2.
        pos[:, :, 0] = [.75, 0, .75, .125, .375, 0]
        valid[1, [1, 4]] = False
        valid[2] = False
    elif case == 'negative':
        origin, width, radius = (1., -1., 2.), .5, .75
        pos[:] = [[1, -1, 2], [.9, -1, 2], [1, -1.5, 2], [1.25, -1, 2], [.5, -1, 1.99], [1, -1, 2.5]]
        valid[1, 0] = False
    elif case == 'support':
        pos[:, 1:4, 2] = [1 - 2.**-24, 1, 1 + 2.**-23]
        pos[:, 4] = [.75, .75, 0]
        pos[:, 5, 0] = 1 - 2.**-26
        capacity = 15
    elif case == 'outer':
        width, radius = .25, .7
        pos[:, :, 0] = [.249, .75, 3., 19., 40., 70.]
        pos[1, 1, 1] = .6
    elif case == 'empty':
        pos[:, :, 2] = np.arange(6) * 5
        valid[1:] = False
        pos[1] = np.inf
        pos[2] = np.nan
    elif case == 'invalid':
        pos[0, 2, 0], pos[1, 3, 1], pos[2, 1, 2] = np.nan, -np.inf, np.inf
        valid[2, 1] = False
    elif case == 'singleton':
        pos, valid = pos[:1, :1], valid[:1, :1]
    elif case == 'motion':
        pos, valid, radius = pos[:, :3], valid[:, :3], .5
        pos[:, :, 0] = [.875, .75, 2.125]
    else:
        nenv = int(case.split('-')[1])
        rng = np.random.default_rng(109 + nenv)
        pos = rng.uniform(-1, 1, (nenv, 7, 3)).astype(np.float32)
        valid = rng.random(pos.shape[:2]) > .18
        pos[~valid] = np.nan
        origin, width, radius = (-.25, .125, .5), .4, 1.15
    return pos, valid, origin, width, radius, capacity


def _check_distance(actual, pos, expected):
    target = np.zeros(expected.pair_valid.shape, np.float32)
    env, slot = np.nonzero(expected.pair_valid)
    first, second = expected.pair[env, slot].T
    delta = pos[env, first] - pos[env, second]
    target[env, slot] = np.sqrt(np.sum(delta * delta, axis=1))
    exact = ~expected.pair_valid | (target == 0) | ~np.isfinite(target)
    assert_array_equal(actual[exact], target[exact], strict=True)
    if target.size:
        finite = np.isfinite(target)
        difference = np.zeros_like(target, dtype=np.float64)
        difference[finite] = np.abs(actual[finite].astype(np.float64) - target[finite])
        ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
        env, slot = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = f'distance ratio={ratio.max():.10g} env={env} slot={slot} max_abs={difference.max():.10g}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def check_case(case, launch):
    from neuron_sim.runtime.conv import CAPACITY
    from neuron_sim.sph.core.sph_cell_neighbors.kernel import build

    pos, valid, origin, width, radius, capacity = _scene(case)
    kernel = build(count=pos.shape[1], origin=origin, cell_size=width, support_radius=radius, capacity=capacity)
    assert 0 < kernel.sbuf_peak <= CAPACITY
    assert kernel.reads == ('pos', 'valid')
    data = SimpleNamespace(nenv=len(pos), pos=pos, valid=valid)
    for step in range(4 if case == 'motion' else 1):
        if case == 'motion':
            pos[0, 1, 0] = (.75, 1.125, 1.5, 2.)[step]
            valid[1, 1] = step % 2 == 0
        batches = [launch(kernel, args) for args in kernel.batches(data)]
        assert len(batches) == (len(pos) + 127) // 128
        actual = {}
        for name, chunks in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
            assert all(chunk.shape[:2] == (128, 1) for chunk in chunks)
            actual[name] = np.concatenate(chunks)[:len(pos), 0]
        finite = np.isfinite(pos).all(axis=2)
        expected = sph_cell_neighbors(pos, valid & finite, origin, width, radius, capacity)
        bad = (valid & ~finite).any(axis=1)
        for name, reference in (*expected._asdict().items(), ('bad_env', bad)):
            if not reference.size:
                assert name not in actual
                continue
            result = actual[name]
            assert result.dtype == np.int32
            assert result.shape == reference.shape + (1,) * (3 - reference.ndim)
            assert_array_equal(result.reshape(reference.shape), reference, err_msg=name)
        if capacity:
            assert actual['distance'].shape == (len(pos), capacity, 1)
            _check_distance(actual['distance'][..., 0], pos, expected)
        else:
            assert 'distance' not in actual
        if case.startswith('crowd-'):
            assert_array_equal(actual['count'].ravel(), [15, 6, 0])
        if case == 'motion':
            assert_array_equal(actual['cell'][0, 1, 0], (0, 1, 1, 2)[step])
            assert_array_equal(actual['pair'][0, 0], ((0, 1), (0, 1), (-1, -1), (1, 2))[step])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_simulated(case):
    check_case(case, lambda kernel, args: kernel.simulate_batch(*args))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(case, tmp_path, monkeypatch):
    from nki import _config

    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    launches = count()

    def launch(kernel, args):
        folder = tmp_path / str(next(launches))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
        assert report['instructions']['DMA'] == kernel.instructions['DMA']
        return outputs

    check_case(case, launch)
