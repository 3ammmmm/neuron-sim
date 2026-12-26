"""Run identical observation streams in NKI and in compiled trn2 physical-address simulation."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.view_channel_covariance import reference as numpy_ref
from neuron_sim.sensors.observation.view_channel_covariance.reference import run
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(dtype).eps * (np.abs(expected) + 1)
    assert np.all(error <= bound), np.max(error / bound)


def check_history(state, obs, mask):
    nenv, samples, groups, width = obs.shape
    counts = np.zeros((nenv, groups), np.int64)
    means = np.zeros((nenv, groups, width))
    products = np.zeros((nenv, groups, width, width))
    for env, group in np.ndindex(counts.shape):
        rows = []
        for sample in range(samples):
            key = env, sample, group
            values = obs[key].tolist()
            if values and all(mask[key]) and all(map(math.isfinite, values)):
                rows.append(values)
        if not rows:
            continue
        counts[env, group] = len(rows)
        center = [math.fsum(column) / len(rows) for column in zip(*rows, strict=True)]
        means[env, group] = center
        for first, second in np.ndindex(width, width):
            products[env, group, first, second] = math.fsum(
                (row[first] - center[first]) * (row[second] - center[second]) for row in rows
            )
    np.testing.assert_array_equal(state.count, counts, strict=True)
    check(state.mean, means, obs.dtype)
    check(state.m2, products, obs.dtype)
    np.testing.assert_array_equal(state.m2, state.m2.swapaxes(-1, -2))
    for ddof in (0, 1):
        covariance, valid = state.covariance(ddof)
        np.testing.assert_array_equal(valid, counts > ddof, strict=True)
        expected = products / np.maximum(counts - ddof, 1)[..., None, None]
        check(covariance, expected, obs.dtype)
        assert not covariance[~valid].any()


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('cuts', [[], [1, 4, 9], [3, 3, 11]])
def test_reference_stream(dtype, nenv, cuts):
    rng = np.random.default_rng(320)
    obs = rng.integers(-8, 9, (nenv, 12, 3, 3)).astype(dtype) / 8
    mask = rng.random(obs.shape) > 0.12
    obs[::2, 3, 1, 0] = np.nan
    obs[1::2, 5, 0, 2] = np.inf
    mask[:, :, 2, 1] = False
    state = None
    start = 0
    for stop in [*cuts, obs.shape[1]]:
        state = run(obs[:, start:stop], state, mask=mask[:, start:stop])
        check_history(state, obs[:, :stop], mask[:, :stop])
        start = stop


def test_merge_mean_correction(dtype):
    left = run(np.tile(np.array([1, 2, 8], dtype), (1, 2, 1, 1)))
    right = run(np.tile(np.array([7, 14, 2], dtype), (1, 4, 1, 1)))
    expected = np.array([[48, 96, -48], [96, 192, -96], [-48, -96, 48]], dtype)
    for state in (left.merge(right), right.merge(left)):
        np.testing.assert_array_equal(state.count, [[6]])
        check(state.mean, np.array([[[5., 10., 4.]]]), dtype)
        check(state.m2, expected[None, None].astype(float), dtype)
        covariance, valid = state.covariance()
        assert valid.item()
        check(covariance, expected[None, None].astype(float) / 5, dtype)
    assert not left.m2.any() and not right.m2.any()


def test_merge_disjoint_histories(dtype):
    rng = np.random.default_rng(32)
    obs = rng.uniform(-1, 1, (7, 15, 4, 2)).astype(dtype)
    mask = np.ones_like(obs, bool)
    mask[:, :6, 0, 1] = False
    mask[:, 6:, 1, 0] = False
    mask[::2, :, 2] = False
    left = run(obs[:, :6], mask=mask[:, :6])
    right = run(obs[:, 6:], mask=mask[:, 6:])
    for state in (left.merge(right), right.merge(left)):
        check_history(state, obs, mask)
    check_history(left, obs[:, :6], mask[:, :6])
    check_history(right, obs[:, 6:], mask[:, 6:])


def test_group_local_rejection(dtype):
    obs = np.array([[[[2, 3], [0, -np.inf]], [[20, 99], [4, 8]], [[1, np.nan], [6, 8]]]], dtype)
    mask = np.ones_like(obs, bool)
    mask[0, 1, 0, 1] = False
    with np.errstate(all='raise'):
        state = run(obs, mask=mask)
    check_history(state, obs, mask)
    np.testing.assert_array_equal(state.count, [[1, 2]])
    np.testing.assert_array_equal(state.mean, [[[2, 3], [5, 8]]])
    np.testing.assert_array_equal(state.covariance()[1], [[False, True]])


def test_reset_before_update(dtype):
    obs = np.arange(129 * 5 * 2 * 2, dtype=dtype).reshape(129, 5, 2, 2)
    ids = [128, 0, 63, 0]
    old = run(obs[:, :3])
    snapshot = [field.copy() for field in old]
    mask = np.ones_like(obs, bool)
    mask[ids, :3] = False
    mask[128, 3:, 1] = False
    mask[127, 3:] = False
    cleared = old.reset(ids)
    check_history(cleared, obs[:, :3], mask[:, :3])
    state = run(obs[:, 3:], old, mask=mask[:, 3:, :, 0], reset_ids=ids)
    check_history(state, obs, mask)
    for original, before, after, reset in zip(old, snapshot, state, cleared, strict=True):
        np.testing.assert_array_equal(original, before)
        np.testing.assert_array_equal(after[127], before[127])
        assert not np.shares_memory(original, after) and not np.shares_memory(original, reset)


@pytest.mark.parametrize('shape', [(2, 0, 3, 2), (2, 4, 0, 3), (2, 4, 3, 0), (0, 4, 3, 2)])
def test_empty_axes(dtype, shape):
    obs = np.zeros(shape, dtype)
    check_history(run(obs), obs, np.ones(shape, bool))


def test_empty_history_identity(dtype):
    obs = np.array([1, 3, 7], dtype).reshape(1, 3, 1, 1)
    full, empty = run(obs), run(obs[:, :0])
    for result in (full.merge(empty), empty.merge(full), run(obs, full, mask=np.zeros_like(obs, bool))):
        for actual, original in zip(result, full, strict=True):
            np.testing.assert_array_equal(actual, original, strict=True)
            assert not np.shares_memory(actual, original)


@pytest.mark.parametrize('ids', [[-1], [2], [0.5], [[0]], [True]])
def test_invalid_reset(ids):
    with pytest.raises(ValueError, match='reset_ids'):
        run(np.zeros((2, 1, 1, 1)), reset_ids=ids)


def test_incompatible_inputs():
    obs = np.zeros((2, 3, 4, 5))
    state = run(obs)
    with pytest.raises(ValueError, match='mask'):
        run(obs, mask=np.ones_like(obs))
    with pytest.raises(ValueError, match='mask'):
        run(obs, mask=np.ones((2, 3), bool))
    with pytest.raises(ValueError, match='ddof'):
        state.covariance(2)
    for incompatible in (obs[:1], obs[:, :, :1], obs[..., :1], obs.astype(np.float32)):
        with pytest.raises(ValueError, match='history'):
            state.merge(run(incompatible))


def _compile(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == 9
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']

    def replay(ports):
        for name, value in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(3)]
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return outputs, replay


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    programs = {}

    def execute(kernel, args):
        if kernel.shapes not in programs:
            folder = tmp_path_factory.mktemp('covariance')
            outputs, programs[kernel.shapes] = _compile(kernel, args, folder)
            return outputs
        return programs[kernel.shapes](args)

    return execute


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, monkeypatch, compiled):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_channel_covariance import kernel as device

    simulate = _conv.Kernel.simulate_batch
    launches = []

    def launch(kernel, *args):
        assert kernel.segment == device.BINDING.segment
        launches.append(kernel.shapes)
        if request.param == 'nki':
            return simulate(kernel, *args)
        return compiled(kernel, args)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    yield launches
    assert launches


def _check(actual, expected, untouched):
    from neuron_sim.sensors.observation.view_channel_covariance import kernel as device

    for name, got, want in zip(device.BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'count':
            np.testing.assert_array_equal(got, want)
            continue
        np.testing.assert_array_equal(got[untouched].view(np.uint32), want[untouched].view(np.uint32))
        error = np.abs(got.astype(np.float64) - want)
        ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(want.astype(np.float64)) + 1))
        assert np.all(ratio <= 1)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [
    ('empty_history', 1), ('correlated', 7), ('reading_mask', 7), ('group_mask', 7),
    ('nonfinite', 7), ('two_batches', 7), ('partial_reset', 129), ('no_samples', 7),
    ('large_counts', 7), ('singleton', 1), ('zero_width', 7),
])
def test_kernel_stream(backend, case, nenv):
    from neuron_sim.sensors.observation.view_channel_covariance import kernel as device

    rng = np.random.default_rng(132)
    shape = (nenv, 5, 2, 3)
    obs = rng.uniform(-1, 1, shape).astype(np.float32)
    mask, state, expected_state, reset_ids = None, None, None, ()
    if case == 'correlated':
        obs[..., 1] = 2 * obs[..., 0] + 1
        obs[..., 2] = -obs[..., 0]
    elif case == 'reading_mask':
        mask = rng.random(shape) > .2
        mask[0, :, 0, 2] = False
    elif case == 'group_mask':
        mask = rng.random(shape[:-1]) > .35
    elif case == 'nonfinite':
        obs[::2, 0, 0, 2] = np.nan
        obs[1::2, 2, 1, 1] = np.inf
        obs[0, :, 1, 0] = -np.inf
    elif case in ('two_batches', 'partial_reset', 'no_samples'):
        first = rng.uniform(1, 3, shape).astype(np.float32)
        selected = rng.random(shape[:-1]) > .25
        state = device.run(first, mask=selected)
        expected_state = numpy_ref.run(first, mask=selected)
        _check(state, expected_state, expected_state.count == 0)
        mask = rng.random(shape) > .1
        mask[::2, :, 1] = False
        if case == 'partial_reset':
            reset_ids = [1, 4, 128, 4]
        if case == 'no_samples':
            obs, mask, reset_ids = obs[:, :0], None, [2]
    elif case == 'large_counts':
        counts = np.array([2**21 - 1, 2**42 - 2, 2**56 + 3, 2**63 - 6, 17, 0, 1], np.int64)
        state = expected_state = numpy_ref.ChannelMoments(np.repeat(counts[:, None], 2, axis=1),
                                                    np.zeros((nenv, 2, 3), np.float32),
                                                    np.zeros((nenv, 2, 3, 3), np.float32))
    elif case == 'singleton':
        obs = obs[:, :1, :1, :1]
        obs.fill(1e25)
    elif case == 'zero_width':
        obs = obs[..., :0]

    before = None if state is None else tuple(field.copy() for field in state)
    expected = numpy_ref.run(obs, expected_state, mask=mask, reset_ids=reset_ids)
    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('kernel called the reference'))
        actual = device.run(obs, state, mask=mask, reset_ids=reset_ids)
    increment = numpy_ref.run(obs, mask=mask).count
    if state is not None:
        for got, original in zip(state, before, strict=True):
            np.testing.assert_array_equal(got, original)
        held = increment == 0
        held[list(reset_ids)] = False
        for got, original in zip(actual, before, strict=True):
            np.testing.assert_array_equal(got[held].view(np.uint8), original[held].view(np.uint8))
    _check(actual, expected, expected.count == 0)
    assert len(backend) == ((nenv + 127) // 128) * (1 + int(case in ('two_batches', 'partial_reset', 'no_samples')))


@pytest.mark.simulator
def test_reset_precedes_overflow(backend):
    from neuron_sim.sensors.observation.view_channel_covariance import kernel as device

    obs = np.ones((1, 5, 2, 3), np.float32)
    state = numpy_ref.run(obs)
    state.count.fill(np.iinfo(np.int64).max)
    with pytest.raises(OverflowError, match='sample count overflow'):
        device.run(obs, state)
    actual = device.run(obs, state, reset_ids=[0])
    expected = numpy_ref.run(obs, state, reset_ids=[0])
    _check(actual, expected, expected.count == 0)
    assert len(backend) == 2
