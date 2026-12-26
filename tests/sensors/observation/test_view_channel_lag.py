"""Independent scalar checks for batched observation lag selection.

Run identical lag histories on the NKI simulator and the allocated trn2 graph.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sensors.observation.view_channel_lag.reference import run
from neuron_sim.sensors.observation.view_channel_lag.reference import run as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scalar(first, second, low, high, *, first_valid=None, second_valid=None, episode=None, min_overlap=2):
    rows, width = first.shape
    counts = np.zeros((rows, high - low + 1), dtype=int)
    scores = np.zeros(counts.shape)
    valid = np.zeros(counts.shape, dtype=bool)
    peaks = np.zeros(rows)
    chosen = np.zeros(rows, dtype=int)
    for row in range(rows):
        start = 0
        if episode is not None:
            for time in range(1, width):
                if episode[row, time] != episode[row, time - 1]:
                    start = time
        candidates = []
        for lag in range(low, high + 1):
            pairs = []
            for time in range(start, width):
                other = time + lag
                if not start <= other < width:
                    continue
                if first_valid is not None and not first_valid[row, time]:
                    continue
                if second_valid is not None and not second_valid[row, other]:
                    continue
                left, right = float(first[row, time]), float(second[row, other])
                if math.isfinite(left) and math.isfinite(right):
                    pairs.append((left, right))
            counts[row, lag - low] = len(pairs)
            if len(pairs) < min_overlap:
                continue
            lefts, rights = zip(*pairs, strict=True)
            if min(lefts) == max(lefts) or min(rights) == max(rights):
                continue
            mean_left = math.fsum(lefts) / len(pairs)
            mean_right = math.fsum(rights) / len(pairs)
            numerator = math.fsum((left - mean_left) * (right - mean_right) for left, right in pairs)
            square_left = math.fsum((left - mean_left) ** 2 for left in lefts)
            square_right = math.fsum((right - mean_right) ** 2 for right in rights)
            score = numerator / math.sqrt(square_left * square_right)
            scores[row, lag - low] = score
            valid[row, lag - low] = True
            candidates.append((score, -abs(lag), -lag))
        if candidates:
            peaks[row], _, negative_lag = max(candidates)
            chosen[row] = -negative_lag
    return counts, scores, valid, chosen, peaks, valid.any(axis=1)


def _reference_check(first, second, low, high, **options):
    expected = _scalar(first, second, low, high, **options)
    with np.errstate(all="raise"):
        result = run(first, second, low, high, **options)
    np.testing.assert_array_equal(result.lags, np.arange(low, high + 1), strict=True)
    for actual, ref in zip(result[1:], expected, strict=True):
        if ref.dtype.kind != "f":
            np.testing.assert_array_equal(actual, ref, strict=True)
            continue
        assert actual.dtype == first.dtype and actual.shape == ref.shape
        ratio = np.abs(actual - ref) / ((np.abs(ref) + 1) * 16 * np.finfo(first.dtype).eps)
        assert np.all(ratio <= 1), ratio.max()
    assert np.all(result.correlation[~result.valid] == 0)
    assert np.all(result.best_correlation[~result.best_valid] == 0)
    return result


@pytest.mark.parametrize("delay", [-4, 0, 3])
def test_signed_shift(dtype, delay):
    first = np.random.default_rng(31).normal(size=(1, 25)).astype(dtype)
    second = np.roll(first, delay, axis=1) * 2 + 7
    result = _reference_check(first, second, -6, 5)
    assert result.best_lag[0] == delay


def test_missing_pairs(dtype):
    first = np.array([[4, 99, 1, 2, np.nan, 5, 7, 3]], dtype=dtype)
    second = np.array([[np.inf, 2, 8, 3, -42, 0, 1, 5]], dtype=dtype)
    result = _reference_check(first, second, -9, 8, first_valid=first != 99, second_valid=second != -42,
                              min_overlap=3)
    assert result.overlap[0, 9] == 5


def test_constant_and_insufficient(dtype):
    first = np.array([[0.1] * 7, range(7), range(7), range(7)], dtype=dtype)
    second = np.array([range(7), [0.3] * 7, range(7), [np.nan] * 7], dtype=dtype)
    second[2, 2:] = np.nan
    result = _reference_check(first, second, -2, 3, min_overlap=3)
    assert not result.best_valid.any()
    np.testing.assert_array_equal(result.overlap[:, 2], [7, 7, 2, 0])


def test_periodic_ties(dtype):
    first = np.tile(np.array([1, -1], dtype=dtype), (2, 8))
    second = first.copy()
    second[1] *= -1
    result = _reference_check(first, second, -6, 6)
    np.testing.assert_array_equal(result.best_lag, [0, -1])


def test_negative_peak(dtype):
    first = np.array([[2, 3, 8, 9, 12]], dtype=dtype)
    result = _reference_check(first, -first, 0, 6, min_overlap=4)
    assert -1 < result.best_correlation[0] < 0
    assert result.best_lag[0] == 1


def test_episode_suffix(dtype):
    first = np.tile(np.arange(8, dtype=dtype), (3, 1))
    second = first.copy()
    second[:, :4] *= -10
    episode = np.array([[1, 1, 2, 2, 1, 1, 1, 1], [0] * 7 + [1], [0] * 8])
    result = _reference_check(first, second, -2, 2, episode=episode, min_overlap=3)
    np.testing.assert_array_equal(result.overlap[:, 2], [4, 1, 8])
    np.testing.assert_array_equal(result.best_valid, [True, False, True])


def test_batched_histories(dtype):
    random = np.random.default_rng(904)
    shape = (129, 39)
    first, second = random.normal(size=(2, *shape)).astype(dtype)
    masks = random.random((2, *shape)) > 0.18
    episode = (np.arange(shape[1]) >= random.integers(0, 39, (129, 1))).astype(int)
    for array in (first, second, masks, episode):
        array.flags.writeable = False
    _reference_check(first, second, -7, 9, first_valid=masks[0], second_valid=masks[1], episode=episode,
                     min_overlap=5)


@pytest.mark.parametrize("width", [0, 1, 2])
def test_short_history(dtype, width):
    first = np.arange(width, dtype=dtype)[None, :]
    result = _reference_check(first, -first, -1, 1, episode=np.zeros_like(first, dtype=int))
    assert result.best_valid[0] == (width == 2)


@pytest.mark.parametrize("scale", ["tiny", "max"])
def test_scale(dtype, scale):
    values = np.array([[-1, 0, 1]], dtype=dtype) * getattr(np.finfo(dtype), scale)
    result = run(values, -values, 0, 0)
    assert result.best_valid[0] and result.best_correlation[0] == -1


@pytest.mark.parametrize("low, high, options", [
    (2, 1, {}), (False, 1, {}), (0, 1.5, {}), (0, 1, {"min_overlap": 1}),
    (0, 1, {"episode": np.ones((1, 3))}), (0, 1, {"second_valid": np.ones(3, dtype=bool)}),
])
def test_invalid_arguments(low, high, options):
    values = np.ones((1, 3))
    with pytest.raises(ValueError):
        run(values, values, low, high, **options)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.sensors.observation.view_channel_lag import kernel as lag

    return lag.build(width=16, radius=17)


def _compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    compile_trn2 = compiled_support.namespace()['compile_trn2']
    package = Path(find_spec('neuronxcc').origin).parent
    work = folder / 'sg00'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    command = None

    def launch(*args):
        nonlocal command
        if command is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, result = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                       '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                       f'--act-root-json={package / "pwp/pwp_bin_trainium/act_info.json"}']
            return result
        for name, values in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', values)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True, capture_output=True)
        return tuple(np.load(path) for path in paths)

    return launch


@pytest.fixture(scope='module')
def compiled(program, tmp_path_factory):
    return _compiled(program, tmp_path_factory.mktemp('lag'))


CASES = ('positive', 'negative', 'missing', 'constant', 'ties', 'episodes', 'negative_only', 'outside',
         'threshold', 'scale', 'dynamic', 'tail', 'two_pairs')


def _inputs(case):
    nenv = {'positive': 1, 'tail': 129}.get(case, 7)
    rng = np.random.default_rng(651 + CASES.index(case))
    first, second = rng.normal(size=(2, nenv, 16)).astype(np.float32)
    low, high = -5, 6
    options = {}
    if case in ('positive', 'negative', 'dynamic'):
        delay = -4 if case == 'negative' else 3
        second = np.roll(first, delay, axis=1) * 2 + 7
        if case == 'dynamic':
            low, high = -4, 1
    elif case in ('missing', 'tail'):
        masks = rng.random((2, nenv, 16)) > .16
        first[::2, 4] = np.nan
        second[1::2, 12] = np.inf
        second[::3, 10] = -np.inf
        options.update(first_valid=masks[0], second_valid=masks[1], min_overlap=5)
        if case == 'tail':
            second[-1] = np.roll(first[-1], -2)
            masks[:, -1] = True
    elif case == 'constant':
        first[::2] = 1.1
        second[1::2] = -5.1
        first[-1] = np.nan
    elif case == 'ties':
        first[:] = np.tile([1., -1.], 8)
        second[:] = first
        second[1::2] *= -1
        low, high = -6, 6
    elif case == 'episodes':
        labels = np.full(first.shape, 2**63 + 17, np.uint64)
        for index, end in enumerate((4, 15, 14, 8, 7, 1, 0)):
            labels[index, 1:end] ^= np.uint64(1 << (index * 10))
        options.update(episode=labels, min_overlap=3)
    elif case == 'negative_only':
        first[:] = np.arange(16, dtype=np.float32) ** 2
        second = -first
        low, high = 0, 5
    elif case == 'outside':
        low, high = 15, 17
    elif case == 'threshold':
        options['min_overlap'] = 15
    elif case == 'two_pairs':
        low, high = 14, 16
        first[:, :2] = [4., -2.]
        second[:, -2:] = [-2., 4.]
    elif case == 'scale':
        first[:] = np.tile([-1, 0, 1, 0], 4)
        first[::2] *= np.finfo(np.float32).max
        first[1::2] *= np.finfo(np.float32).tiny
        second = -first
        low = high = 0
    return (first, second, low, high), options


def _kernel_check(program, launch, args, options):
    from neuron_sim.sensors.observation.view_channel_lag import kernel as lag

    expected = reference(*args, **options)
    data = lag.bind(*args, **options)

    def checked(*inputs):
        outputs = launch(*inputs)
        for index, output in enumerate(outputs):
            assert output.dtype == (np.float32 if index in (1, 4) else np.int32)
            if index in (2, 5):
                assert np.isin(output, (0, 1)).all()
            if index < 3:
                assert not output[:, :, :program.radius + data.low].any()
                assert not output[:, :, program.radius + data.high + 1:].any()
        return outputs

    actual = lag.evaluate(program, data, checked)
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        if target.dtype != np.float32:
            assert_array_equal(value, target, strict=True, err_msg=name)
            continue
        assert value.shape == target.shape and value.dtype == target.dtype
        error = np.abs(value.astype(np.float64) - target)
        ratio = error / ((np.abs(target.astype(np.float64)) + 1) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1), name
    assert not actual.correlation[~actual.valid].any()
    assert not actual.best_correlation[~actual.best_valid].any()
    assert np.all(np.abs(actual.correlation) <= 1)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(program, case):
    _kernel_check(program, program.simulate_batch, *_inputs(case))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(program, compiled, case):
    _kernel_check(program, compiled, *_inputs(case))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_reuse(level, program, request):
    launch = program.simulate_batch if level == 'nki' else request.getfixturevalue('compiled')
    (first, second, low, high), options = _inputs('positive')
    original = _kernel_check(program, launch, (first, second, low, high), options)
    assert original.best_lag.item() == 3
    restricted = _kernel_check(program, launch, (first, second, -2, 1), options)
    assert restricted.best_lag.item() != 3
    masked = _kernel_check(program, launch, (first, second, low, high), {'second_valid': np.zeros_like(second, bool)})
    assert not masked.best_valid.item()


@pytest.mark.simulator
@pytest.mark.parametrize('width', [0, 1, 2])
def test_nki_short(width):
    from neuron_sim.sensors.observation.view_channel_lag import kernel as lag

    first = np.arange(width, dtype=np.float32)[None, :]
    for actual, expected in zip(lag.run(first, -first, -1, 1), reference(first, -first, -1, 1), strict=True):
        assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_async_history(level, tmp_path):
    from neuron_sim.sensors.observation.view_channel_lag import kernel as lag

    program = lag.build(width=39, radius=9)
    rng = np.random.default_rng(904)
    first, second = rng.normal(size=(2, 129, 39)).astype(np.float32)
    masks = rng.random((2, 129, 39)) > .18
    labels = (np.arange(39) >= rng.integers(0, 39, (129, 1))).astype(np.int64)
    options = dict(first_valid=masks[0], second_valid=masks[1], episode=labels, min_overlap=5)
    launch = program.simulate_batch if level == 'nki' else _compiled(program, tmp_path)
    _kernel_check(program, launch, (first, second, -7, 9), options)
