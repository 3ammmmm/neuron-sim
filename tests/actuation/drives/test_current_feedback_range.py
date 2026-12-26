"""Run identical feedback streams through NKI and a physical-address trn2 replay.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.drives.current_feedback_range.reference import run
from neuron_sim.actuation.drives.current_feedback_range.reference import run as reference
from neuron_sim.types import Model, Option
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def settings(dtype):
    return dict(thresholds=np.array([[1, 2], [0.75, 1.75]], dtype), zero=np.array([[13, 16], [17, 12]]),
                gain=np.array([[[6, 8], [2, 3]], [[8, 6], [3, 2]]], dtype), max_code=np.array([31, 29]),
                kp=np.array([1.25, 0.875], dtype), ki=np.array([2, 3], dtype),
                voltage_limit=np.array([7, 6], dtype), resistance=np.array([1, 1.5], dtype),
                inductance=np.array([0.25, 0.375], dtype))


def scalar(state, target, emf, dt, config, motor):
    current, wide, integral = state
    low, high = map(float, config['thresholds'][motor])
    threshold = low if wide else high
    if abs(current) >= high:
        wide = True
    elif abs(current) <= low:
        wide = False
    origin = int(config['zero'][motor, int(wide)])
    negative, positive = map(float, config['gain'][motor, int(wide)])
    last = int(config['max_code'][motor])
    raw = origin + current * (negative if current < 0 else positive)
    code = min(range(last, -1, -1), key=lambda number: abs(number - raw))
    measured = (code - origin) / (negative if code < origin else positive)
    error = target - measured
    limit = float(config['voltage_limit'][motor])
    request = integral + float(config['kp'][motor]) * error
    voltage = min(limit, max(-limit, request))
    if (request - voltage) * error <= 0:
        integral += dt * float(config['ki'][motor]) * error
    resistance = float(config['resistance'][motor])
    inductance = float(config['inductance'][motor])
    equilibrium = (voltage - emf) / resistance
    decay = math.exp(-resistance * dt / inductance) if inductance else 0.0
    advanced = equilibrium + (current - equilibrium) * decay
    margins = [(abs(current), threshold), (raw, 0), (raw, last), (abs(request), limit)]
    if 0 < raw < last:
        margins.append((raw, math.floor(raw) + 0.5))
    result = wide, code, not 0 <= raw <= last, measured, voltage, abs(request) > limit, integral, advanced
    return result, margins


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_closed_loop(dtype, nenv):
    rng = np.random.default_rng(630)
    config = settings(dtype)
    shape = (nenv, 2)
    current = rng.uniform(-9, 9, shape).astype(dtype)
    integral = rng.uniform(-1, 1, shape).astype(dtype)
    wide = rng.random(shape) > 0.5
    emf = rng.uniform(-0.4, 0.4, shape).astype(dtype)
    history = current.astype(float), wide.copy(), integral.astype(float)
    worst = 0.0
    near = decisions = 0
    eps = np.finfo(dtype).eps.item()
    for step, goal in enumerate([18, -18, 0.3, -0.6] * 5):
        order = rng.permutation(nenv)
        current, wide, integral, emf = (field[order] for field in (current, wide, integral, emf))
        history = tuple(field[order] for field in history)
        target = rng.normal(goal, 0.25, shape).astype(dtype)
        actual = run(current, wide, integral, target, emf, 0.125, **config)
        expected = np.empty((8, *shape))
        for row, motor in np.ndindex(shape):
            state = tuple(field[row, motor].item() for field in history)
            result, margins = scalar(state, float(target[row, motor]), float(emf[row, motor]), 0.125, config, motor)
            expected[:, row, motor] = result
            near += sum(abs(value - bound) < 16 * eps * (abs(bound) + 1) for value, bound in margins)
            decisions += len(margins)
        history = expected[7], expected[0], expected[6]
        assert actual.valid.shape == (nenv,) and actual.valid.dtype == np.bool_ and actual.valid.all()
        for index, (field, ref) in enumerate(zip(actual[:-1], expected, strict=True)):
            assert field.shape == shape
            if index in (0, 1, 2, 5):
                assert field.dtype == (np.int64 if index == 1 else np.bool_)
                np.testing.assert_array_equal(field, ref)
            else:
                assert field.dtype == dtype
                ratio = abs(field - ref) / (16 * eps * (abs(ref) + 1))
                assert np.all(ratio <= 1), (step, index, ratio.max())
                worst = max(worst, ratio.max())
        current, wide, integral = actual.current, actual.wide, actual.integral
    assert near <= 0.01 * decisions


def test_reference_range_memory(dtype):
    current = np.array([[1.4, -1.4], [1.4, -1.4]], dtype)
    wide = np.array([[False, False], [True, True]])
    zeros = np.zeros_like(current)
    result = run(current, wide, zeros, zeros, zeros, 0.125, **settings(dtype))
    np.testing.assert_array_equal(result.wide, wide)
    np.testing.assert_array_equal(result.code, [[24, 6], [20, 8]])
    for field in (result.measured, result.voltage, result.integral, result.current):
        assert np.all(field[0] != field[1])


def test_switch_and_hold(dtype):
    wide = np.array([[False, True]])
    zeros = np.zeros((1, 2), dtype)
    for sample, expected in [([2, -0.75], [True, False]), ([-1.5, 1.5], [True, False]),
                             ([-1, -1.75], [False, True]), ([0, 0], [False, False])]:
        current = np.array([sample], dtype)
        result = run(current, wide, zeros, zeros, zeros, 0, **settings(dtype))
        np.testing.assert_array_equal(result.wide, [expected])
        np.testing.assert_array_equal(result.current, current)
        np.testing.assert_array_equal(result.integral, zeros)
        wide = result.wide
    np.testing.assert_array_equal(result.code, [[13, 17]])
    np.testing.assert_array_equal(result.measured, zeros)


def test_bipolar_codes(dtype):
    current = np.array([[-0.25, 0.25], [0.0625, -0.0625], [-8, 8.5], [-10, 10]], dtype)
    zeros = np.zeros_like(current)
    result = run(current, zeros.astype(bool), zeros, zeros, zeros, 0.125, **settings(dtype))
    np.testing.assert_array_equal(result.code, [[12, 19], [14, 17], [0, 29], [0, 29]])
    np.testing.assert_array_equal(result.saturated, [[False, False]] * 3 + [[True, True]])
    np.testing.assert_array_equal(result.measured, np.array([[-1/6, 1/3], [0.125, 0], [-8, 8.5], [-8, 8.5]], dtype))


def test_sustained_clipping_and_reversal(dtype):
    config = settings(dtype)
    config['inductance'][:] = 0
    current = np.array([[10, -10]], dtype)
    wide = np.zeros_like(current, bool)
    integral = np.array([[0.5, -0.75]], dtype)
    for sign in [1] * 6 + [-1] * 6:
        target = np.array([[30, -30]], dtype) * sign
        result = run(current, wide, integral, target, -target / 2, 0.125, **config)
        assert result.saturated.all() and result.limited.all()
        np.testing.assert_array_equal(result.voltage, [[sign * 7, -sign * 6]])
        np.testing.assert_array_equal(result.current, [[sign * 22, -sign * 14]])
        np.testing.assert_array_equal(result.integral, [[0.5, -0.75]])
        current, wide, integral = result.current, result.wide, result.integral


def test_integral_unwinds(dtype):
    zeros = np.zeros((1, 2), dtype)
    result = run(zeros, zeros.astype(bool), np.array([[10, -9]], dtype), np.array([[-1, 2]], dtype),
                 zeros, 0.125, **settings(dtype))
    assert result.limited.all()
    np.testing.assert_array_equal(result.integral, [[9.75, -8.25]])


def test_bad_rows_and_ownership(dtype):
    current = np.full((7, 2), 3, dtype)
    integral = np.ones_like(current)
    target = np.zeros_like(current)
    emf = np.zeros_like(current)
    wide = np.zeros_like(current, bool)
    current[1, 0] = np.nan
    integral[2, 1] = np.inf
    target[3, 0] = -np.inf
    emf[4, 1] = np.nan
    current[5, 1] = np.finfo(dtype).max
    inputs = current, wide, integral, target, emf
    before = [field.copy() for field in inputs]
    with np.errstate(all='raise'):
        result = run(*inputs, 0.125, **settings(dtype))
    np.testing.assert_array_equal(result.valid, [True] + [False] * 5 + [True])
    bad = ~result.valid
    assert (result.code[bad] == -1).all()
    for field in (result.measured, result.voltage, result.saturated, result.limited, result.wide):
        assert not field[bad].any()
    np.testing.assert_array_equal(result.current[bad], np.nan_to_num(current[bad]))
    np.testing.assert_array_equal(result.integral[bad], np.nan_to_num(integral[bad], posinf=0))
    clean = run(*(field[:1] for field in before), 0.125, **settings(dtype))
    for field, single in zip(result, clean, strict=True):
        np.testing.assert_array_equal(field[[0, 6]], np.repeat(single, 2, axis=0))
        assert not any(np.shares_memory(field, source) for source in inputs)
    for field, original in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(field, original)


@pytest.mark.parametrize(('key', 'value'), [('thresholds', 1), ('gain', 0), ('zero', 31), ('max_code', 10),
                                            ('resistance', 0), ('inductance', -1), ('ki', np.nan)])
def test_invalid_settings(dtype, key, value):
    config = settings(dtype)
    config[key][:] = value
    zeros = np.zeros((1, 2), dtype)
    with pytest.raises(ValueError):
        run(zeros, zeros.astype(bool), zeros, zeros, zeros, 0.125, **config)


def frame(count):
    current = np.full((count, 2), [1.4, -1.4], np.float32)
    wide = np.zeros_like(current, bool)
    wide[1::2] = True
    return dict(current=current, wide=wide, integral=np.zeros_like(current), target=np.zeros_like(current),
                back_emf=np.zeros_like(current), timestep=.125, **settings(np.float32))


def compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.current_feedback_range import kernel as feedback

    tools = compiled_support.namespace()
    inputs, = program.batches(feedback.bind(**frame(2)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = tools['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                             simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert_array_equal(initial[1][:2, 0, 0], [[24, 6], [20, 8]])
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*ports):
        for name, value in zip(program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run(command, cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.actuation.drives.current_feedback_range import kernel as feedback

    program = feedback.build(2)
    execute = program.simulate_batch
    if request.param == 'trn2':
        execute = compiled(program, tmp_path_factory.mktemp('feedback'))

    def checked_batch(*ports):
        outputs = execute(*ports)
        for name, value in zip(program.writes, outputs, strict=True):
            assert value.shape == (128, 1, 1, 1 if name == 'valid' else 2)
            if name in ('wide', 'saturated', 'limited', 'valid'):
                assert value.dtype == np.int32 and ((value == 0) | (value == 1)).all()
            else:
                assert value.dtype == (np.int32 if name == 'code' else np.float32)
        return outputs

    program.simulate_batch = checked_batch

    def step(args):
        data = feedback.bind(**args)
        output = program.simulate(data)
        for name in ('current', 'wide', 'integral'):
            assert not np.shares_memory(getattr(output, name), getattr(data, name))
        return feedback.CurrentFeedbackResult(*(getattr(output, name) for name in program.writes))

    return step


def compare(actual, expected):
    worst = 0.
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype != np.float32:
            assert_array_equal(got, want, err_msg=name)
        else:
            assert np.isfinite(got).all()
            bound = 16 * np.finfo(np.float32).eps * (abs(want.astype(np.float64)) + 1)
            ratio = abs(got.astype(np.float64) - want) / bound
            assert np.all(ratio <= 1), (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
            worst = max(worst, ratio.max())


def stream(launch, args, controls):
    reference_args = args.copy()
    for target, emf in controls:
        for state in (args, reference_args):
            state.update(target=target, back_emf=emf)
        expected = reference(**reference_args)
        actual = launch(args)
        compare(actual, expected)
        for state, result in ((args, actual), (reference_args, expected)):
            state.update(current=result.current, wide=result.wide, integral=result.integral)
        yield actual


@pytest.mark.parametrize('count', [1, 7, 129])
def test_stream(launch, count):
    rng = np.random.default_rng(163)
    args = frame(count)
    shape = args['current'].shape
    args['current'] = rng.uniform(-4, 4, shape).astype(np.float32)
    args['integral'] = rng.uniform(-1, 1, shape).astype(np.float32)
    controls = [(rng.uniform(-9, 9, shape).astype(np.float32), rng.uniform(-2, 2, shape).astype(np.float32))
                for _ in range(6)]
    for actual in stream(launch, args, controls):
        assert actual.valid.all()


def test_kernel_range_memory(launch):
    args = frame(2)
    args['timestep'] = 0.
    for result in stream(launch, args, [(args['target'], args['back_emf'])] * 3):
        assert_array_equal(result.wide, [[False, False], [True, True]])
        assert_array_equal(result.code, [[24, 6], [20, 8]])


def test_switch_then_hold(launch):
    args = frame(129)
    args['kp'][:] = args['ki'][:] = args['inductance'][:] = 0
    args['current'][:] = [2., -.75]
    args['wide'][:] = [False, True]
    controls = [(args['target'], np.full_like(args['current'], values))
                for values in ((-1.5, 2.25), (1., -3.), (1.5, -2.25), (0., 0.))]
    for result, pair in zip(stream(launch, args, controls), [(True, False)] * 2 + [(False, True)] * 2, strict=True):
        assert_array_equal(result.wide, np.broadcast_to(pair, result.wide.shape))


@pytest.mark.parametrize('dt', [1e-7, .375])
def test_mixed_windings(launch, dt):
    args = frame(7)
    args['inductance'][1] = 0
    args['timestep'] = dt
    args['back_emf'][:] = [-2.25, 3.125]
    compare(launch(args), reference(**args))


def test_switch_and_quantize(launch):
    args = frame(6)
    args['current'][:] = [[-.25, .25], [.0625, -.0625], [-8, 8.5], [-10, 10], [2, -1.75], [-1, .75]]
    actual = launch(args)
    compare(actual, reference(**args))
    assert_array_equal(actual.code[:4], [[12, 19], [14, 17], [0, 29], [0, 29]])
    assert_array_equal(actual.saturated[2:4], [[False, False], [True, True]])
    assert_array_equal(actual.wide[4:], [[True, True], [False, False]])


def test_reverse_and_unwind(launch):
    args = frame(7)
    args['inductance'][:] = 0
    args['integral'][:] = [10, -9]
    drive = np.full_like(args['current'], [30, -30])
    controls = [(drive, -drive / 2)] * 2 + [(np.full_like(drive, [4, -3]), drive / 2), (-drive, drive / 2)]
    first, held, reverse, last = stream(launch, args, controls)
    assert_array_equal(first.integral, held.integral)
    assert reverse.limited.all() and held.saturated.all()
    assert (reverse.integral[:, 0] < held.integral[:, 0]).all()
    assert (last.current[:, 0] < 0).all() and (last.current[:, 1] > 0).all()


def test_disabled(launch):
    args = frame(7)
    args['voltage_limit'][:] = 0
    args['ki'][:] = 0
    args['integral'][:] = [.25, -.375]
    args['timestep'] = 0.
    actual = launch(args)
    compare(actual, reference(**args))
    assert_array_equal(actual.voltage, 0.)
    assert_array_equal(actual.integral, args['integral'])
    assert_array_equal(actual.current, args['current'])


def test_bad_rows(launch):
    args = frame(129)
    args['current'][0, 1] = np.nan
    args['integral'][1, 0] = np.inf
    args['target'][2, 1] = -np.inf
    args['back_emf'][127, 0] = np.nan
    args['current'][3, 0] = np.finfo(np.float32).max
    actual = launch(args)
    expected = reference(**args)
    compare(actual, expected)
    assert_array_equal(np.flatnonzero(~actual.valid), [0, 1, 2, 3, 127])
    for name in ('measured', 'voltage', 'integral', 'current'):
        assert_array_equal(getattr(actual, name)[~actual.valid], getattr(expected, name)[~actual.valid])
    assert_array_equal(actual.code[~actual.valid], -1)
    assert_array_equal(actual.current[~actual.valid], np.nan_to_num(args['current'][~actual.valid]))
    assert_array_equal(actual.code[128], actual.code[4])


@pytest.mark.simulator
def test_dispatch():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.current_feedback_range import kernel as feedback
    from tests.support import kernel_contract_checks as _testing

    args = frame(129)
    model = Model(Option(), {'nu': 2}, {}, {}, np.float32)
    with _testing.simulator_only():
        output, info = _conv.run_segment(model, feedback.bind(**args), feedback.BINDING.segment)
    assert info['executed'] == 'simulator'
    compare(feedback.CurrentFeedbackResult(*(getattr(output, name) for name in feedback.BINDING.writes)),
            reference(**args))
