"""Compare complete texture demand queues on both NKI and scheduled trn2 BIR."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.render.texture.texture_page_requests.reference import texture_page_requests as reference
from neuron_sim.render.texture.texture_page_requests.reference import texture_page_requests
from tests.support import compiled
from tests.support.chip_probe import resources


def _frames(case):
    loaded = (3, 2, -1, 0)
    other = (3, 1, -1, 0)
    repeated = (2, 2, -1, 0)
    pages = np.array([[[repeated, other, repeated], [loaded, repeated, other]]], np.int32)
    weights = np.array([[[2, 6, 2], [100, 3, 50]]], np.float32)
    visible = np.array([[[True, True, True], [True, True, False]]])
    resident = np.array([[loaded, loaded]], np.int32)
    if case == 'rebind':
        yield pages, weights, visible, resident, 1
        yield pages[:, ::-1], weights[:, ::-1], visible[:, ::-1], resident, 1
        yield pages, weights, visible, np.array([[repeated, repeated]], np.int32), 1
        yield pages, weights, ~visible, resident, 1
        yield pages, weights * 2, visible, resident, 1
        yield pages + 1, weights, visible, resident, 1
    elif case == 'zero_capacity':
        yield pages, weights, visible, resident, 0
    elif case == 'all_resident':
        yield pages, weights, visible, np.array([[other, loaded, repeated, loaded]], np.int32), 4
    elif case == 'invalid_keys':
        pages[0, 0, 0, 0] = -1
        pages[0, 0, 1, 1] = -1
        pages[0, 1, 1] = (0, 0, -1, -1)
        weights[0, 0, :2] = 1000
        yield pages, weights, visible, resident, 3
    elif case == 'merged_tie':
        weights[0, 0, 1] = 7
        yield pages[:, ::-1, ::-1], weights[:, ::-1, ::-1], visible[:, ::-1, ::-1], resident, 1
    elif case == 'exact_keys':
        tied = [loaded, repeated, other, (3, 2, -2, 0), (3, 2, -1, -1), (3, 2, -1, 1),
                (16777217, 2, -1, 0), (16777216, 2, -1, 0), (3, 2, -2147483648, 2147483647)]
        pages = np.array([[tied[::-1]]], np.int32)
        weights = np.ones(pages.shape[:-1], np.float32)
        yield pages, weights, weights > 0, resident, 8
        yield pages[:, :, ::-1], weights, weights > 0, resident, 8
    elif case == 'empty':
        yield pages[:, :, :0], weights[:, :, :0], visible[:, :, :0], resident[:, :0], 3
    elif case == 'inactive':
        weights[0] = [[np.inf, -np.inf, np.nan], [0, -1, 9]]
        yield pages, weights, visible, resident, 3
        pages = pages.copy()
        pages[0, 0, 0, 0] = -1
        pages[0, 0, 1, 1] = -1
        yield pages, np.ones_like(weights), visible, resident, 3
    elif case == 'padding':
        yield pages, weights, visible, resident[:, :0], 9
    elif case == 'fractional':
        weights = np.random.default_rng(185).random((7, 3, 5), dtype=np.float32)
        pages = np.zeros((*weights.shape, 4), np.int32)
        pages[:, :, 2, 3] = -7
        resident = np.empty((7, 0, 4), np.int32)
        yield pages, weights, weights > 0, resident, 4
        yield pages[:, ::-1], weights[:, ::-1], weights[:, ::-1] > 0, resident, 4
    elif case == 'cross_batch':
        rng = np.random.default_rng(185)
        pool = rng.integers([0, 0, -5, -5], [4, 3, 6, 6], (12, 4), dtype=np.int32)
        shape = (129, 2, 2, 4)
        pages = pool[rng.integers(len(pool), size=shape)]
        resident = pool[rng.integers(len(pool), size=(129, 3))]
        weights = rng.integers(1, 100, size=shape).astype(np.float32) / 64
        visible = rng.random(shape) < .8
        visible[127] = False
        yield pages, weights, visible, resident, 5
    elif case == 'blocks':
        rng = np.random.default_rng(85)
        pool = rng.integers([0, 0, -2, -2], [4, 3, 3, 3], size=(20, 4), dtype=np.int32)
        shape = (7, 3, 4, 5)
        pages = pool[rng.integers(len(pool), size=shape)]
        resident = pool[rng.integers(len(pool), size=(7, 5))]
        weights = rng.integers(1, 100, size=shape).astype(np.float32) / 64
        visible = rng.random(shape) < .75
        yield pages, weights, visible, resident, 12
    else:
        raise AssertionError(case)


def _compiled(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]
    program = None

    def launch(*inputs):
        nonlocal program
        if program is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] <= kernel.instructions['DMA']
            program, = work.glob('bir_debug.*after-hbm_usage*.json')
            return result
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return launch


def _check(actual, expected):
    for name in ('pages', 'count', 'overflow', 'overflow_count'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    valid = np.arange(expected.pages.shape[1]) < expected.count[:, None]
    np.testing.assert_array_equal(actual.pages[..., 0] >= 0, valid)
    np.testing.assert_array_equal(actual.weights[~valid], 0.)
    assert actual.weights.dtype == np.float32 and actual.weights.shape == expected.weights.shape
    error = np.abs(actual.weights.astype(np.float64) - expected.weights)
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + expected.weights.astype(np.float64)))
    assert np.all(ratio <= 1)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['rebind', 'zero_capacity', 'exact_keys', 'empty', 'inactive', 'padding',
                                  'fractional', 'cross_batch', 'blocks', 'all_resident', 'invalid_keys', 'merged_tie'])
def test_requests(backend, case, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.texture.texture_page_requests import kernel as requests

    frames = list(_frames(case))
    spec, _ = requests.bind(*frames[0])
    kernel = requests.build(spec)
    assert kernel is requests.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if backend == 'trn2':
        launch = _compiled(kernel, tmp_path)
    for inputs in frames:
        layout, data = requests.bind(*inputs)
        assert layout == spec
        if backend == 'nki':
            actual, info = _conv.run_segment(spec, data, requests.BINDING.segment)
            assert info['executed'] == 'simulator'
        else:
            batches = [launch(*args) for args in kernel.batches(data)]
            assert len(batches) == (data.nenv + 127) // 128
            fields = {}
            for name, parts in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
                target = getattr(data, name)
                raw = np.concatenate(parts)[:data.nenv].reshape(target.shape)
                assert raw.dtype == (np.float32 if name == 'weights' else np.int32)
                if name == 'overflow':
                    assert np.all((raw == 0) | (raw == 1))
                fields[name] = raw.astype(target.dtype, copy=False)
            actual = data.replace(**fields)
        _check(actual, reference(*inputs))


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(pages, weights, visible, resident, capacity):
    actual = texture_page_requests(pages, weights, visible, resident, capacity)
    nenv = len(pages)
    expected = np.full((nenv, capacity, 4), -1, pages.dtype)
    totals = np.zeros((nenv, capacity), np.float64)
    counts = np.zeros(nenv, np.int32)
    overflow = np.zeros(nenv, np.int32)
    for env in range(nenv):
        loaded = set(map(tuple, resident[env]))
        contributions = {}
        for index in np.ndindex(weights.shape[1:]):
            slot = (env, *index)
            key = tuple(pages[slot])
            value = float(weights[slot])
            if not visible[slot] or key in loaded or min(key[:2]) < 0:
                continue
            if math.isfinite(value) and value > 0:
                contributions.setdefault(key, []).append(value)
        ranked = sorted((-math.fsum(values), key) for key, values in contributions.items())
        counts[env] = min(capacity, len(ranked))
        overflow[env] = max(0, len(ranked) - capacity)
        for slot, (negative, key) in enumerate(ranked[:capacity]):
            expected[env, slot] = key
            totals[env, slot] = -negative

    np.testing.assert_array_equal(actual.pages, expected, strict=True)
    np.testing.assert_array_equal(actual.count, counts, strict=True)
    np.testing.assert_array_equal(actual.overflow_count, overflow, strict=True)
    np.testing.assert_array_equal(actual.overflow, overflow > 0, strict=True)
    assert actual.weights.shape == totals.shape and actual.weights.dtype == weights.dtype
    assert np.all(actual.weights[totals == 0] == 0)
    ratio = np.abs(actual.weights.astype(float) - totals) / (16 * np.finfo(weights.dtype).eps * (1 + totals))
    assert np.all(ratio <= 1)
    return actual


@pytest.mark.parametrize('capacity', [0, 1, 2, 4])
def test_merge_before_truncation(dtype, capacity):
    repeated, other, loaded = (2, 1, -1, 4), (3, 1, -1, 4), (2, 0, -1, 4)
    pages = np.array([[[repeated, other, repeated], [loaded, repeated, other]]], np.int32)
    weights = np.array([[[2, 6, 2], [100, 3, 50]]], dtype)
    visible = np.array([[[True, True, True], [True, True, False]]])
    result = check(pages, weights, visible, np.array([[loaded, loaded]]), capacity)
    assert result.overflow_count[0] == max(2 - capacity, 0)
    if capacity:
        np.testing.assert_array_equal(result.pages[0, 0], repeated)
        assert result.weights[0, 0] == 7


def test_exact_residency_and_tie_break(dtype):
    loaded = (3, 2, -1, 0)
    tied = [(2, 2, -1, 0), (3, 1, -1, 0), (3, 2, -2, 0), (3, 2, -1, -1), (3, 2, -1, 1)]
    pages = np.array([[tied[::-1] + [loaded]]], np.int64)
    weights = np.ones(pages.shape[:-1], dtype)
    resident = np.array([[loaded]], np.int32)
    for samples in (pages, pages[:, :, ::-1]):
        result = check(samples, weights, weights > 0, resident, 4)
        np.testing.assert_array_equal(result.pages[0], tied[:4])
        assert result.overflow_count[0] == 1


def test_same_page_separate_environments(dtype):
    pages = np.broadcast_to(np.array([7, 0, -1, -1]), (3, 2, 4))
    weights = np.array([[4, 5], [1, 2], [7, 8]], dtype)
    resident = np.full((3, 1, 4), -1)
    resident[1] = pages[1, 0]
    result = check(pages, weights, weights > 0, resident, 1)
    np.testing.assert_array_equal(result.weights[:, 0], [9, 0, 15])


@pytest.mark.parametrize('shape', [(7, 0, 3), (1, 2, 0), (1, 2, 4)])
def test_empty_or_inactive(dtype, shape):
    pages = np.zeros((*shape, 4), np.int32)
    weights = np.ones(shape, dtype)
    if weights.size:
        weights[0, 0] = [0, -1, np.nan, np.inf]
        pages[0, 1, 0, 0] = -1
        pages[0, 1, 1, 1] = -1
    visible = np.ones(shape, bool)
    visible[:, 1:, 2:] = False
    result = check(pages, weights, visible, np.empty((shape[0], 0, 4), np.int32), 3)
    assert not result.count.any()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dictionary_reference(dtype, nenv):
    rng = np.random.default_rng(85)
    pool = rng.integers([0, 0, -2, -2], [4, 3, 3, 3], size=(20, 4), dtype=np.int32)
    shape = (nenv, 3, 4, 5)
    pages = pool[rng.integers(len(pool), size=shape)]
    resident = pool[rng.integers(len(pool), size=(nenv, 5))]
    weights = rng.integers(1, 100, size=shape).astype(dtype) / 64
    visible = rng.random(shape) < 0.75
    check(pages, weights, visible, resident, 12)


def test_fractional_weights_camera_permutation(dtype):
    rng = np.random.default_rng(42)
    weights = rng.random((1, 5, 23)).astype(dtype)
    pages = np.zeros((*weights.shape, 4), np.int32)
    resident = np.empty((1, 0, 4), np.int32)
    forward = check(pages, weights, weights > 0, resident, 2)
    backward = check(pages, weights[:, ::-1], weights > 0, resident, 2)
    np.testing.assert_array_equal(forward.weights, backward.weights)
