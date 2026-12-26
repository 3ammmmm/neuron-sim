"""Force, ownership and conservation checks of SPH pair-force accumulation on physical NKI batches.

The compiled cases compare physical trn2 force-gather batches with the reference across frames.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def check(pair, force_i, valid, particles, group=1):
    import nki

    from neuron_sim.sph.core import sph_force_accumulate as kernel
    from tests.support.kernel_contract_checks import simulator_only

    expected, counts = sph_pair_force_gather(pair, force_i, valid, particles)
    with simulator_only(), patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual, seen = kernel.run(pair, force_i, valid, particles, G=group)
    assert simulate.call_count == (len(pair) + 128 * group - 1) // (128 * group)
    np.testing.assert_array_equal(seen, counts, strict=True)
    assert actual.shape == expected.shape and actual.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    np.testing.assert_array_equal(actual[expected == 0], 0)
    ratio = np.zeros(expected.shape, np.float64)
    reference = expected[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - reference) / (np.abs(reference) + 1)
    if ratio.size:
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (worst, ratio[worst])
    return actual, seen


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('edges', [
    pytest.param([[5, 1]], id='single'),
    pytest.param([[0, 4], [4, 2], [6, 4], [4, 5]], id='star'),
    pytest.param([[6, 2], [2, 0], [0, 4]], id='chain'),
    pytest.param([[1, 3], [3, 5], [5, 1]], id='ring'),
])
def test_last_frame(edges, nenv):
    pair = np.broadcast_to(np.array(edges, np.int32), (nenv, len(edges), 2))
    scale = np.arange(1, nenv * len(edges) + 1, dtype=np.float32).reshape(nenv, -1, 1)
    force_i = scale * np.array([0.5, -2, 0.125], np.float32)
    valid = np.ones(pair.shape[:2], bool)
    valid[-1, 0] = False
    before, _ = check(pair, force_i, valid, 8)
    valid[-1, 0] = True
    force_i[-1, 0] = [-13, 3, 7.5]
    after, _ = check(pair, force_i, valid, 8)
    np.testing.assert_array_equal(before[:-1], after[:-1])
    np.testing.assert_array_equal((after - before)[-1, edges[0][0]], force_i[-1, 0])
    np.testing.assert_array_equal((after - before)[-1, edges[0][1]], -force_i[-1, 0])
    np.testing.assert_array_equal(after.sum(axis=1), 0)


@pytest.mark.simulator
def test_repeated_reverse_and_zero():
    pair = np.array([[[0, 2], [2, 0], [0, 2], [1, 0], [2, 3]]])
    force_i = np.array([[[1, -2, 3], [1, -2, 3], [0, 0, 0], [4, 5, -6], [-4, -5, 6]]], np.float32)
    force, count = check(pair, force_i, np.ones((1, 5), bool), 5)
    np.testing.assert_array_equal(force[0], [[-4, -5, 6], [4, 5, -6], [-4, -5, 6], [4, 5, -6], [0, 0, 0]])
    np.testing.assert_array_equal(count[0], [4, 1, 4, 1, 0])
    np.testing.assert_array_equal(force.sum(axis=1), 0)


@pytest.mark.simulator
def test_slot_order():
    pair = np.array([[[2, 0], [1, 2], [2, 3]]])
    force_i = np.array([[[2**26, 1, -7], [2**26, 2, 2], [1, 3, 9]]], np.float32)
    force, _ = check(pair, force_i, np.ones((1, 3), bool), 4)
    np.testing.assert_array_equal(force[0, 2], [1, 2, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_runtime_endpoints_and_padding(group):
    nenv = 128 * group + 1
    env = np.arange(nenv)[:, None]
    pair = (np.array([[0, 5], [3, 0], [0, 1], [1, 3], [0, 5]]) + env[..., None]) % 7
    valid = (env + np.arange(5)) % 3 != 0
    force_i = np.random.default_rng(104).normal(size=(nenv, 5, 3)).astype(np.float32)
    pair[~valid] = [-1, 99]
    force_i[~valid] = [np.nan, np.inf, -np.inf]
    check(pair, force_i, valid, 7, group)


@pytest.mark.simulator
def test_nonfinite_only_at_active_endpoints():
    pair = np.broadcast_to([[0, 3], [1, 2]], (7, 2, 2))
    force_i = np.ones((7, 2, 3), np.float32)
    force_i[3, 0] = [np.nan, np.inf, -np.inf]
    check(pair, force_i, np.ones((7, 2), bool), 4)


@pytest.mark.simulator
@pytest.mark.parametrize('particles, slots', [(0, 0), (4, 0), (4, 3)])
def test_empty(particles, slots):
    pair = np.full((129, slots, 2), -1, np.int32)
    force_i = np.full((129, slots, 3), np.nan, np.float32)
    force, count = check(pair, force_i, np.zeros((129, slots), bool), particles)
    np.testing.assert_array_equal(force, 0)
    np.testing.assert_array_equal(count, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('edge', [[-1, 0], [0, 2], [1, 1], [0, 2**32 + 1]])
def test_invalid_active_pair(edge):
    from neuron_sim.sph.core import sph_force_accumulate as kernel

    with pytest.raises(ValueError, match='distinct particle IDs'):
        kernel.run([[edge]], np.ones((1, 1, 3), np.float32), [[True]], 2)


PARTICLES = 6


@pytest.fixture
def compiler(monkeypatch):
    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    return compiled.fresh()


def _inputs(nenv, edges, cancel):
    pair = np.tile(np.asarray(edges, np.int32), (nenv, 1, 1))
    pair[-1, 2] = [4, 1]
    scale = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None]
    force_i = scale * np.array([[1.5, -2, 0.25], [-3, 1, 4], [7, -5, 2]], np.float32)
    if cancel:
        force_i[:, 1] = force_i[:, 0]
    valid = np.tile([True, True, False], (nenv, 1))
    if nenv > 1:
        valid[1, 1] = False
        valid[2] = False
        force_i[2] = [np.nan, np.inf, -np.inf]
        force_i[3, 0] = [np.nan, np.inf, -np.inf]
        valid[4] = True
    return SimpleNamespace(nenv=nenv, pair=pair, force_i=force_i, pair_valid=valid)


def _check_force(actual, expected, indices):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(actual[~finite], expected[~finite])
    np.testing.assert_array_equal(actual[expected == 0], 0)
    reference = expected[finite].astype(np.float64)
    ratio = np.zeros(expected.shape, np.float64)
    ratio[finite] = np.abs(actual[finite] - reference) / (np.abs(reference) + 1)
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    location = (indices[worst[0]], *worst[1:])
    assert ratio[worst] <= 16 * np.finfo(np.float32).eps, (location, ratio[worst])


def _run(compiler, kernel, data, folder):
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        start = 128 * batch
        indices = np.arange(start, start + 128)
        indices[indices >= data.nenv] = 0
        expected, counts = sph_pair_force_gather(data.pair[indices], data.force_i[indices],
                                                 data.pair_valid[indices], PARTICLES)
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        stats = compiler.instruction_counts(artifacts)
        assert size > 0 and stats.get('COPY_PREDICATED', 0) > 0
        force, count = outputs
        assert force.shape == (128, 1, PARTICLES, 3)
        assert count.shape == (128, 1, PARTICLES, 1)
        np.testing.assert_array_equal(count[:, 0, :, 0], counts, strict=True)
        _check_force(force[:, 0], expected, indices)
        batches.append((force[:, 0], count[:, 0, :, 0]))
    assert len(batches) == (data.nenv + 127) // 128
    return tuple(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True))


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('edges,cancel', [
    pytest.param([[2, 0], [1, 2], [2, 3]], True, id='cancel'),
    pytest.param([[2, 1], [2, 4], [2, 0]], False, id='star'),
    pytest.param([[0, 2], [2, 3], [3, 0]], False, id='triangle'),
])
def test_compiled_frames(compiler, tmp_path, nenv, edges, cancel):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core import sph_force_accumulate

    kernel = sph_force_accumulate.build(PARTICLES, len(edges), G=1)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    data = _inputs(nenv, edges, cancel)
    before, old_count = _run(compiler, kernel, data, tmp_path / 'initial')
    assert old_count[-1, 2] == 2
    if cancel:
        np.testing.assert_array_equal(before[-1, 2], 0)
    data.pair_valid[-1, 1:] = [False, True]
    data.pair[-1, 2] = edges[2]
    data.force_i[-1, 2] = [-13, 3.5, 7]
    after, new_count = _run(compiler, kernel, data, tmp_path / 'replaced')
    for old, new in ((before, after), (old_count, new_count)):
        np.testing.assert_array_equal(old[:-1], new[:-1], strict=True)
        np.testing.assert_array_equal(old[:, 5], 0)
        np.testing.assert_array_equal(new[:, 5], 0)
    assert not np.array_equal(before[-1, 2], after[-1, 2])
    assert not np.array_equal(old_count[-1], new_count[-1])
