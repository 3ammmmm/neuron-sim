"""Hand-computed traces and independent valid-interval histories.

Compare independent dwell histories across real NKI and physical trn2 BIR simulation.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sensors.observation.view_dwell_events.reference import view_dwell_events
from neuron_sim.sensors.observation.view_dwell_events.reference import view_dwell_events as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(result, generation, active, elapsed, fired, pulse, dtype):
    for actual, expected, kind in (
        (result.state.generation, generation, generation.dtype),
        (result.state.active, active, bool), (result.state.elapsed, elapsed, dtype),
        (result.state.fired, fired, bool), (result.pulse, pulse, bool),
    ):
        assert actual.dtype == kind
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(('samples', 'steps', 'active', 'elapsed', 'fired', 'pulse'), [
    ([2, 4, 2, 0, 2, 5], [1]*6, '011001', [0, 1, 2, 0, 0, 1], '001000', '001000'),
    ([5, 0, 5, 0], [1, 2, 1, 2], '1010', [1, 0, 1, 0], '0000', '0000'),
    ([4, 3, 2, 2], [0, .25, 1, .5], '1111', [0, .25, 1.25, 1.75], '0001', '0001'),
    ([4, 0, 4, 2], [2, 1, .5, 2], '1011', [2, 0, .5, 2.5], '1001', '1001'),
    ([4, None, 4, 2], [2, 10, .5, 2], '1111', [2, 2, 2.5, 4.5], '1111', '1000'),
    ([4, np.nan, np.inf, -np.inf, 2], [1, 5, 6, 7, 1], '11111', [1, 1, 1, 1, 2], '00001', '00001'),
], ids=['hysteresis', 'too_short', 'uneven', 'rearm', 'masked_exit', 'nonfinite'])
def test_reference_trace(dtype, samples, steps, active, elapsed, fired, pulse):
    state = None
    generation = np.array([3])
    for frame, sample in enumerate(samples):
        value = 0 if sample is None else sample
        result = view_dwell_events(np.array([[value]], dtype), 3.5, .5, 1.625, steps[frame],
                                   valid=[sample is not None], state=state, generation=generation)
        check(result, generation, [[active[frame] == '1']], [[elapsed[frame]]],
              [[fired[frame] == '1']], [[pulse[frame] == '1']], dtype)
        state = result.state


def test_long_stay(dtype):
    generation = np.array([0])
    state = None
    for frame in range(64):
        result = view_dwell_events(np.array([[5, 4]], dtype), 3, 1, [0, .875], .25,
                                   generation=generation, state=state)
        check(result, generation, [[True, True]], [[(frame + 1) / 4]*2],
              [[True, frame >= 3]], [[frame == 0, frame == 3]], dtype)
        state = result.state


def test_exact_edges(dtype):
    generation = np.arange(129)
    values = np.full((129, 3), 5, dtype)
    values[-1] = [4, 5, 5]
    steps = np.full(129, 2, dtype)
    steps[-1] = 1
    first = view_dwell_events(values, 4, 1, [1.5, 1, 1.5], steps, generation=generation)
    expected = np.ones_like(values, bool)
    expected[-1] = [False, True, False]
    check(first, generation, np.ones_like(expected), np.repeat(steps[:, None], 3, axis=1),
          expected, expected, dtype)
    near = np.count_nonzero(values == 4) + np.count_nonzero(steps[:, None] == [1.5, 1, 1.5])
    values[-1] = [2, 1, 2]
    second = view_dwell_events(values, 4, 1, [1.5, 1, 1.5], 1, generation=generation, state=first.state)
    active = np.ones_like(expected)
    active[-1, 1] = False
    duration = np.full_like(values, 3)
    duration[-1] = [2, 0, 2]
    check(second, generation, active, duration, active, active & ~expected, dtype)
    if dtype == np.float32:
        near += np.count_nonzero(values == 1)
        assert near * 100 <= 2 * values.size


def test_partial_clear_before_invalid(dtype):
    values = np.full((3, 2), 4, dtype)
    generation = np.arange(3)
    first = view_dwell_events(values, 3, 1, .75, 1, generation=generation)
    generation[2] += 1
    reset = np.array([[True, False], [False, True], [False, False]])
    second = view_dwell_events(values, 3, 1, .75, 2, generation=generation, state=first.state,
                               reset=reset, valid=[False, True, False])
    check(second, generation, [[0, 1], [1, 1], [0, 0]], [[0, 1], [3, 2], [0, 0]],
          [[0, 1], [1, 1], [0, 0]], [[0, 0], [0, 1], [0, 0]], dtype)
    check(first, np.arange(3), np.ones_like(reset), np.ones_like(values),
          np.ones_like(reset), np.ones_like(reset), dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_interval_history(dtype, nenv):
    rng = np.random.default_rng(33)
    generation = np.arange(nenv)
    enter, exit, dwell = [3, 6, 0], [1, 2, -3], [.6875, 1.0625, .3125]
    history = [[[] for _ in enter] for _ in generation]
    state = None
    for frame in range(32):
        changed = rng.random(nenv) < .08
        reset = rng.random(nenv) < .1
        changed[-1] = frame in (5, 6, 19)
        reset[-1] = frame in (11, 12, 26)
        generation[changed] += 1
        steps = rng.integers(1, 6, nenv).astype(dtype) / 8
        values = rng.integers(-5, 9, (nenv, 3)).astype(dtype) + .5
        valid = rng.random(values.shape) > .2
        values[rng.random(values.shape) < .05] = np.nan
        result = view_dwell_events(values, enter, exit, dwell, steps, generation=generation,
                                   valid=valid, reset=reset, state=state)
        elapsed = np.zeros_like(values)
        pulse = np.zeros_like(valid)
        for row, intervals in enumerate(history):
            for channel, parts in enumerate(intervals):
                if changed[row] or reset[row]:
                    parts.clear()
                value = values[row, channel]
                if valid[row, channel] and np.isfinite(value):
                    if value < exit[channel]:
                        parts.clear()
                    elif parts or value > enter[channel]:
                        parts.append(float(steps[row]))
                        pulse[row, channel] = sum(parts[:-1]) < dwell[channel] <= sum(parts)
                elapsed[row, channel] = sum(parts)
        check(result, generation, elapsed > 0, elapsed, elapsed >= dwell, pulse, dtype)
        state = result.state


def compiled(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    package = Path(find_spec('neuronxcc').origin).parent
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    command = None

    def launch(*args):
        nonlocal command
        if command is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, first = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
            graph, = work.glob('bir_debug.*after-hbm_usage*.json')
            command = [package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim',
                       '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                       f'--program-dir={folder}', f'--act-root-json={package / "pwp/pwp_bin_trainium/act_info.json"}']
            return first
        for name, value in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run(command, cwd=work, check=True, capture_output=True)
        return tuple(np.load(path) for path in outputs)

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request, tmp_path_factory):
    from neuron_sim.sensors.observation.view_dwell_events.kernel import build
    from tests.support import kernel_contract_checks as _testing

    program = build(3)
    launch = program.simulate_batch if request.param == 'nki' else compiled(program, tmp_path_factory.mktemp('dwell'))

    def checked(*args):
        outputs = launch(*args)
        for value, index in zip(outputs, (5, 7, 8, 9, 10), strict=True):
            assert value.shape == program.shapes[index] and value.dtype == program.dtypes[index]
        for bits in (outputs[1], outputs[3], outputs[4]):
            assert ((bits == 0) | (bits == 1)).all()
        return outputs

    def run(*args, **kwargs):
        if request.param == 'nki':
            with _testing.simulator_only():
                return program.advance(checked, *args, **kwargs)
        return program.advance(checked, *args, **kwargs)

    return run


def trajectory(runner, frames):
    actual = expected = None
    near = total = 0
    pulses = []
    tolerance = 16 * np.finfo(np.float32).eps
    for sample, enter, exit, dwell, dt, options in frames:
        args = (sample, enter, exit, dwell, dt)
        target = reference(*args, state=expected, **options)
        result = runner(*args, state=actual, **options)
        actual, expected = result.state, target.state
        for got, want in zip((*actual, result.pulse), (*expected, target.pulse), strict=True):
            np.testing.assert_array_equal(got, want, strict=True)
        pulses.append(result.pulse)
        close = np.zeros_like(sample, bool)
        for value, threshold in ((sample, enter), (sample, exit), (expected.elapsed, dwell)):
            threshold = np.asarray(threshold, np.float32)
            close |= abs(value - threshold) < tolerance * (abs(threshold) + 1)
        near += close.sum()
        total += sample.size
    assert near * 100 <= total
    return np.stack(pulses)


@pytest.mark.parametrize(('samples', 'steps', 'pulse'), [
    ([2, 5, 2, 0, 2, 5], [1] * 6, '001000'),
    ([5, 0, 5, 0], [1, 2, 1, 2], '0000'),
    ([5, 3, 2, 2, 5], [0, .25, 1, .5, 2], '00010'),
    ([5, 0, 5, 2], [2, 1, .5, 2], '1001'),
    ([5, None, 5, 2], [1, 10, .5, 2], '0001'),
    ([5, np.nan, np.inf, -np.inf, 2], [1, 5, 6, 7, 1], '00001'),
], ids=['hysteresis', 'too_short', 'variable_dt', 'rearm', 'masked_exit', 'nonfinite'])
def test_kernel_trace(runner, samples, steps, pulse):
    frames = [(np.full((1, 3), value or 0, np.float32), 4, 1, 1.625, step,
               dict(generation=[-1], valid=[value is not None])) for value, step in zip(samples, steps, strict=True)]
    result = trajectory(runner, frames)
    np.testing.assert_array_equal(result[:, 0, 0], [bit == '1' for bit in pulse])


def test_partial_reset(runner):
    sample = np.full((7, 3), 5, np.float32)
    generation = np.arange(7) + 2**48
    frames = []
    for tick in range(12):
        valid = np.ones(sample.shape, bool)
        reset = np.zeros(sample.shape, bool)
        if tick in (2, 3):
            generation[[0, 1, 2, 3]] += [1, 2**16, 2**32, 2**48]
            valid[1] = False
            reset[4:, 1] = True
            valid[5, 1] = False
        frames.append((sample, 4, 1, [0, .875, 1.875], .5,
                       dict(generation=generation.copy(), valid=valid, reset=reset)))
    trajectory(runner, frames)


def test_reconfigure(runner):
    rows = np.arange(65)
    sample = np.full((len(rows), 3), 3, np.float32)
    sample[7:] = (rows[7:, None] + np.arange(3)) % 8 - 2.25
    frames = []
    for tick in range(5):
        steps = (rows.astype(np.float32) + tick) / 8
        enter = [2, 4 - tick, 4 if tick == 3 else 2]
        exit = [-1, -2, 3.5 if tick == 3 else 1]
        dwell = [1.1875, .5625, 2.0625] if tick < 2 else [.4375, .3125, .6875]
        frames.append((sample, enter, exit, dwell, steps, dict(generation=rows, reset=(rows == 3) & (tick == 2))))
    trajectory(runner, frames)


def test_tail_edges(runner):
    rows = np.arange(129)
    generation = rows.astype(np.uint64) + 2**63
    first = np.full((129, 3), 5, np.float32)
    first[-1, 0] = 4
    second = np.full_like(first, 2)
    second[-1, 1] = 1
    steps = np.full(129, 2, np.float32)
    steps[-1] = 1
    frames = [(first, 4, 1, [1.5, 1, 1.5], steps, dict(generation=generation)),
              (second, 4, 1, [1.5, 1, 1.5], 1, dict(generation=generation)),
              (first, 4, 1, [1.5, 1, 1.5], 2, dict(generation=generation + (rows == 128)))]
    pulses = trajectory(runner, frames)
    np.testing.assert_array_equal(pulses[:, -1], [[0, 1, 0], [1, 0, 1], [1, 1, 1]])
