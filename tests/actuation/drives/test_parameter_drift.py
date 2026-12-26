"""Closed-form and scalar-history checks for batched parameter drift, independent float32 trajectories including
the physical tail environment, and replay of one scheduled trn2 drift program with fresh HBM inputs every frame."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.parameter_drift.reference import parameter_drift
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype):
    assert actual.dtype == dtype and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert ratio.max() <= 1


def reference_exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_decay_from_initial_state(dtype):
    initial = np.array([[1.25, -2, 0.75]], dtype=dtype)
    baseline = np.array([2, -1, 0], dtype=dtype)
    tau = np.array([0.5, 2, 4], dtype=dtype)
    bias = initial.copy()
    elapsed = 0
    for step in (0.125, 0.5, 0, 1, 0.25, 4):
        elapsed += step
        value, bias = parameter_drift(baseline, bias, np.full_like(bias, np.nan), step, tau,
                                      np.zeros(3), [[-5, 5]] * 3)
        expected = initial * np.exp(-elapsed / tau.astype(np.float64))
        check(bias, expected, dtype)
        check(value, baseline + expected, dtype)


@pytest.mark.parametrize('step', [1e-10, 0.375, 1000])
def test_innovation_scale(dtype, step):
    step = dtype(step)
    sample = np.array([[-2, 3]], dtype=dtype)
    value, bias = parameter_drift([0, 0], np.zeros_like(sample), sample, step, [1, 1], [2, 2], [[-8, 8]] * 2)
    expected = sample.astype(np.float64) * (2 * math.sqrt(-math.expm1(-2 * float(step))))
    check(bias, expected, dtype)
    reference_exact(value, bias)


def test_clipping_does_not_feed_back(dtype):
    baseline = np.array([1, -2, 3], dtype=dtype)
    bias = np.array([[8, -8, 2]], dtype=dtype)
    for upper, lower in [(2, -3), (2, -3), (2, -3), (1.5, -2.5)]:
        value, bias = parameter_drift(baseline, bias, np.zeros_like(bias), math.log(2), [1] * 3, [1] * 3,
                                      [[0, 2], [-3, 0], [3, 3]])
        reference_exact(value, np.array([[upper, lower, 3]], dtype=dtype))
    check(bias, np.array([[0.5, -0.5, 0.125]]), dtype)


def test_hold_disable_restore_and_resume(dtype):
    bias = np.array([[1, -0.0]] * 5, dtype=dtype)
    baseline = np.array([2, 1], dtype=dtype)
    config = dict(baseline=baseline, tau=[1, 1], sigma=[1, 1], bounds=[[-4, 4]] * 2)
    rows = np.arange(5)
    value, held = parameter_drift(**config, bias=bias, innovation=np.full_like(bias, np.nan),
                                 dt=(rows != 0).astype(dtype), frozen=(rows == 1) | (rows == 4), enabled=rows != 2,
                                 restore=rows == 3, reset=rows == 4)
    reference_exact(held[:3], bias[:3])
    reference_exact(held[3:], np.zeros_like(held[3:]))
    reference_exact(value, np.array([[3, 1], [3, 1], [2, 1], [2, 1], [2, 1]], dtype=dtype))
    value, resumed = parameter_drift(**config, bias=held, innovation=np.zeros_like(bias), dt=1)
    expected = np.array([[1, 0]] * 3 + [[0, 0]] * 2) / math.e
    check(resumed, expected, dtype)
    check(value, baseline + expected, dtype)


def test_reset_takes_current_innovation_but_restore_skips_it(dtype):
    bias = np.full((3, 1), 2, dtype=dtype)
    value, updated = parameter_drift([1], bias, np.ones_like(bias), 1, [1], [1], [[0, 5]],
                                     reset=[True, False, True], restore=[False, False, True])
    noise = math.sqrt(1 - math.exp(-2))
    expected = np.array([[noise], [noise + 2 / math.e], [0]])
    check(updated, expected, dtype)
    check(value, expected + 1, dtype)
    reference_exact(updated[2], np.zeros(1, dtype=dtype))
    reference_exact(value[2], np.ones(1, dtype=dtype))


def test_group_isolation(dtype):
    sample = np.array([[1, -2, 0.5], [2, 0, 1]], dtype=dtype)
    config = dict(baseline=[0] * 4, bias=np.zeros((2, 4), dtype=dtype), dt=1, tau=[1] * 4,
                  sigma=[1] * 4, group=[2, 0, 2, 1], bounds=[[-8, 8]] * 4)
    before, history = parameter_drift(**config, innovation=sample)
    sample[1, 2] = -3
    after, changed = parameter_drift(**config, innovation=sample)
    reference_exact(before, history)
    reference_exact(after, changed)
    reference_exact(before[:, 0], before[:, 2])
    reference_exact(after[:, 0], after[:, 2])
    np.testing.assert_array_equal(before != after, [[False] * 4, [True, False, True, False]])
    check(after, sample[:, [2, 0, 2, 1]].astype(np.float64) * math.sqrt(1 - math.exp(-2)), dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_history(dtype, nenv):
    rng = np.random.default_rng(5432)
    baseline = np.array([1, -0.5, 0, 2], dtype=dtype)
    tau = np.array([0.3, 1, 2, 0.75], dtype=dtype)
    sigma = np.array([0.5, 0.8, 0, 1.25], dtype=dtype)
    bounds = np.array([[0.5, 2], [-1, 0.75], [-1, 1], [0, 3]], dtype=dtype)
    group = np.array([1, 0, 2, 1])
    bias = rng.normal(size=(nenv, 4)).astype(dtype)
    reference = bias.astype(np.float64)
    for frame in range(48):
        sample = rng.normal(size=(nenv, 3)).astype(dtype)
        dt = rng.choice([0, 0.05, 0.2, 1], size=nenv).astype(dtype)
        frozen = rng.random(bias.shape) < 0.2
        enabled = rng.random(bias.shape) >= 0.1
        reset = (np.arange(nenv) + frame) % 13 == 5
        restore = (np.arange(nenv) + frame) % 17 == 6
        for field in (baseline, bias, sample, dt, tau, sigma, bounds, group, enabled, frozen, reset, restore):
            field.flags.writeable = False
        value, updated = parameter_drift(baseline, bias, sample, dt, tau, sigma, bounds, group=group,
                                         enabled=enabled, frozen=frozen, reset=reset, restore=restore)
        expected = np.empty_like(reference)
        for row in range(nenv):
            for col, slot in enumerate(group):
                if reset[row] or restore[row]:
                    reference[row, col] = 0
                if enabled[row, col] and not (restore[row] or frozen[row, col]):
                    decay = math.exp(-float(dt[row]) / float(tau[col]))
                    noise = float(sigma[col]) * float(sample[row, slot]) * math.sqrt(1 - decay**2)
                    reference[row, col] = decay * reference[row, col] + noise
                raw = float(baseline[col]) + (reference[row, col] if enabled[row, col] else 0)
                low, high = bounds[col]
                expected[row, col] = min(float(high), max(float(low), raw))
        check(updated, reference, dtype)
        check(value, expected, dtype)
        held = (frozen | ~enabled | (dt == 0)[:, None]) & ~(reset | restore)[:, None]
        reference_exact(updated[held], bias[held])
        for edge in bounds.T:
            at_edge = expected == edge
            reference_exact(value[at_edge], np.broadcast_to(edge, value.shape)[at_edge])
        bias = updated


@pytest.mark.parametrize('invalid', [dict(tau=[0]), dict(sigma=[-1]), dict(dt=-1), dict(dt=np.nan),
                                     dict(group=[-1]), dict(group=[1]), dict(bounds=[[1, 2]]),
                                     dict(frozen=[1]), dict(reset=[False, True])])
def test_invalid_configuration(dtype, invalid):
    config = dict(baseline=[0], bias=np.zeros((1, 1), dtype=dtype), innovation=np.ones((1, 1), dtype=dtype),
                  dt=1, tau=[1], sigma=[1], bounds=[[-1, 1]])
    with pytest.raises(ValueError):
        parameter_drift(**(config | invalid))


GROUP = (2, 0, 2, 1)
CASES = ('mixed', 'freeze', 'restore', 'routing', 'clip', 'scale')
LIMIT = 16 * float(np.finfo(np.float32).eps)


def frames(case, nenv):
    rng = np.random.default_rng(154 + nenv)
    rows = np.arange(nenv)
    for step, duration in enumerate((0.125, 0.5, 0., 0.25, 1.)):
        sample = rng.standard_normal((nenv, 3), dtype=np.float32)
        baseline = np.array([1, -0.5, 0, 2], np.float32)
        tau = np.array([0.3, 1, 2, 0.75], np.float32)
        sigma = np.array([0.5, 0.8, 0, 1.25], np.float32)
        bounds = np.array([[0.5, 2], [-1, 0.75], [-1, 1], [0, 3]], np.float32)
        dt = np.full(nenv, duration, np.float32)
        enabled = np.ones((nenv, 4), bool)
        frozen = np.zeros_like(enabled)
        reset = np.zeros(nenv, bool)
        restore = np.zeros(nenv, bool)
        if case == 'mixed':
            dt = rng.choice(np.array([0, 0.05, 0.2, 1], np.float32), nenv)
            enabled = rng.random(enabled.shape) > 0.2
            frozen = rng.random(enabled.shape) < 0.3
            reset = (rows + step) % 5 == 2
            restore = (rows + step) % 7 == 3
        elif case == 'freeze':
            enabled[:, step % 4] = False
            frozen[:, (step + 1) % 4] = True
            frozen[-1] = step in (1, 2)
            if step == 1:
                sample[-1] = np.nan
        elif case == 'restore':
            reset[-1] = step in (1, 3)
            restore[-1] = step == 3
            frozen[-1, 1] = True
            enabled[-1, 2] = False
            if step == 3:
                sample[-1] = np.nan
        elif case == 'routing':
            sigma[:] = tau[:] = 1
            reset[:] = step == 0
            sample.fill(0)
            sample[-1, step % 3] = step + 1
        elif case == 'clip':
            sample.fill(np.nan)
            sigma.fill(0)
            tau.fill(0.5)
            bounds[2] = [-0.01, 0.01]
        elif case == 'scale':
            dt.fill((1e-10, 0.0625, 1e-6, 0.07, 1000)[step])
            tau[:] = [1, 0.25, 4, 0.01]
            sigma[:] = [1, 0, 0.5, 2]
            sample[:, 0] = np.nan
            reset[:] = step == 0
        yield dict(baseline=baseline, innovation=sample, dt=dt, tau=tau, sigma=sigma, bounds=bounds,
                   enabled=enabled, frozen=frozen, reset=reset, restore=restore)


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def compare(actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    assert actual.shape == expected.shape
    reference = expected.astype(np.float64)
    error = np.abs(actual - reference)
    ratio = error / (LIMIT * (1 + np.abs(reference)))
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return float(error.max()), float(ratio.max())


def trajectory(run, case, nenv):
    from neuron_sim.actuation.drives.parameter_drift import kernel as drift

    bias = np.random.default_rng(nenv).standard_normal((nenv, 4), dtype=np.float32)
    if case == 'clip':
        bias[:] = [8, -8, 2, -4]
    reference = bias.copy()
    maxima = np.zeros((2, 2))
    for args in frames(case, nenv):
        value, reference = parameter_drift(**args, bias=reference, group=GROUP)
        data = drift.bind(**args, bias=bias)
        previous = bias.copy()
        result = run(data)
        exact(bias, previous)
        visible = args['enabled'] & ~args['restore'][:, None]
        active = visible & ~args['frozen'] & (args['dt'][:, None] > 0)
        cleared = (args['reset'] | args['restore'])[:, None]
        held = np.where(cleared, np.float32(0), previous)
        exact(result.bias[~active], held[~active])
        baseline = np.broadcast_to(args['baseline'], bias.shape)
        exact(result.value[~visible], baseline[~visible])
        raw = baseline + reference
        lower, upper = args['bounds'].T
        clipped = visible & ((raw < lower) | (raw > upper))
        exact(result.active, active)
        exact(result.clipped, clipped)
        exact(result.value[clipped], value[clipped])
        near = visible & np.any(np.abs(raw[..., None] - args['bounds']) < LIMIT * (1 + np.abs(args['bounds'])), axis=2)
        assert near.sum() <= 0.01 * raw.size
        maxima = np.maximum(maxima, [compare(result.bias, reference), compare(result.value, value)])
        bias = result.bias


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_simulated_history(case, nenv):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.parameter_drift import kernel as drift
    from tests.support import kernel_contract_checks as _testing

    model = drift.DriftSpec(4, 3, GROUP)
    kernel = drift.build(model)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def run(data):
        with _testing.simulator_only():
            result, info = _conv.run_segment(model, data, 'parameter_drift')
        assert info['executed'] == 'simulator'
        return result

    with patch.object(kernel, 'simulate_batch', wraps=kernel.simulate_batch) as launch:
        trajectory(run, case, nenv)
    assert launch.call_count == 5 * ((nenv + 127) // 128)


@pytest.mark.simulator
@pytest.mark.parametrize('width', [1, 2, 4])
def test_identity_groups(width):
    from neuron_sim.actuation.drives.parameter_drift import kernel as drift
    from tests.support import kernel_contract_checks as _testing

    bias = np.zeros((259, 3), np.float32)
    sample = np.random.default_rng(92).standard_normal(bias.shape, dtype=np.float32)
    args = ([1, 0, -1], bias, sample, 0.2, [1, 2, 3], [1, 1, 1], [[-3, 3]] * 3)
    masks = dict(enabled=np.arange(len(bias)) % 2 == 0, frozen=False, reset=True)
    value, history = parameter_drift(*args, **masks)
    kernel = drift.build(drift.DriftSpec(3, 3), G=width)
    with _testing.simulator_only():
        result = kernel.simulate(drift.bind(*args, **masks))
    compare(result.bias, history)
    compare(result.value, value)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [None, (0,), (0, -1), (0, 3), (0., 1.)])
def test_bad_routing(group):
    from neuron_sim.actuation.drives.parameter_drift import kernel as drift

    with pytest.raises(ValueError):
        drift.DriftSpec(2, 3, group)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.parameter_drift import kernel as drift

    folder = tmp_path_factory.mktemp('drift')
    compiler = compiled_support.namespace()
    kernel = drift.build(drift.DriftSpec(4, 3, GROUP))
    data = drift.bind(**next(frames('mixed', 128)), bias=np.zeros((128, 4), np.float32))
    inputs, = kernel.batches(data)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] == len(kernel.reads) + len(kernel.writes)
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*ports):
        for name, port in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        outputs = tuple(np.load(path) for path in paths)
        for output, dtype in zip(outputs, (np.float32, np.float32, np.int32, np.int32), strict=True):
            assert output.shape == (128, 1, 4, 1) and output.dtype == dtype
            if dtype == np.int32:
                assert np.all((output == 0) | (output == 1))
        return outputs

    for actual, initial in zip(replay(*inputs), first, strict=True):
        np.testing.assert_array_equal(actual, initial, strict=True)
    with patch.object(kernel, 'simulate_batch', new=replay):
        yield kernel.simulate


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_compiled_history(compiled, case, nenv):
    trajectory(compiled, case, nenv)
