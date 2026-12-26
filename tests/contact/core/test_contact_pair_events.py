"""Replay compact contact frames against independent per-identity histories.

Replay each device's own event stream, including retired history entries.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.contact.core.contact_pair_events.reference import contact_pair_events
from neuron_sim.contact.core.contact_pair_events.reference import contact_pair_events as reference
from tests.support.chip_probe import resources

FRAMES = (
    (),
    ((7, 2, .3), (1, 3, .8), (2, 7, .4), (5, 1, .2)),
    ((1, 5, .1), (2, 7, .9), (3, 1, .2), (1, 3, .6)),
    ((3, 1, 0), (6, 4, .5)),
    ((1, 3, .1), (7, 2, .7)),
    (),
    (),
    ((2, 7, .25),),
    ((7, 2, .15), (2, 7, .35)),
    ((7, 2, .5),),
    (),
)


def _reference(history, records, generation, dt):
    points = {}
    for first, second, impulse in records:
        identity = (generation, (min(first, second), max(first, second)))
        points.setdefault(identity, []).append(float(impulse))
    result = []
    for identity in sorted(history.keys() | points.keys()):
        if identity in points:
            current = sum(points[identity])
            samples = history.setdefault(identity, [])
            samples.append((float(dt), current))
            phase = 'start' if len(samples) == 1 else 'stay'
        else:
            samples = history.pop(identity)
            current = 0
            phase = 'end'
        duration = total = 0.0
        for elapsed, impulse in samples:
            duration += elapsed
            total += impulse
        result.append((*identity, phase, duration, current, total, len(samples)))
    return result


def _reference_check(events, expected, dtype):
    assert len(events) == len(expected)
    peak = 0.0
    for event, want in zip(events, expected, strict=True):
        assert (event.generation, event.geom, event.phase) == want[:3]
        steps = want[-1]
        for actual, target, rounds in zip(event[3:], want[3:6], (steps, 1, steps), strict=True):
            assert type(actual) is dtype
            if dtype is np.float64 or target == 0:
                assert actual == target
            else:
                bound = 16 * float(np.finfo(np.float32).eps) * rounds * (abs(target) + 1)
                ratio = abs(float(actual) - target) / bound
                assert ratio <= 1
                peak = max(peak, ratio)
    return peak


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frame_replay(nenv, dtype, record_property):
    histories = [{} for _ in range(nenv)]
    generation = np.zeros(nenv, dtype=np.int64)
    previous = None
    peak = 0.0
    for frame in range(len(FRAMES)):
        if frame in (8, 9):
            generation[-1] += 1
        if frame == 3:
            generation[1::3] += 1
        dt = dtype(.01 * (frame + 1))
        geom = np.full((nenv, 4, 2), -1, np.int32)
        impulses = np.full((nenv, 4), np.nan, dtype)
        counts = np.zeros(nenv, np.int32)
        expected = []
        for env, history in enumerate(histories):
            offset = 0 if env == nenv - 1 else env % 4
            records = [(first, second, dtype(value * (env + 1)))
                       for first, second, value in FRAMES[(frame + offset) % len(FRAMES)]]
            counts[env] = len(records)
            for slot, (first, second, value) in enumerate(records):
                geom[env, slot] = first, second
                impulses[env, slot] = value
            expected.append(_reference(history, records, int(generation[env]), dt))
        previous = contact_pair_events(geom, counts, impulses, generation, dt, previous)
        assert previous.generation == tuple(generation)
        for events, row in zip(previous.events, expected, strict=True):
            peak = max(peak, _reference_check(events, row, dtype))
    record_property('max_error_ratio', peak)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reuse_and_empty_capacity(dtype):
    geom = np.array([[[9, 0], [4, 2]]])
    values = np.array([[1, 2]], dtype)
    generation = np.array([4])
    first = contact_pair_events(geom, [2], values, generation, .5)
    geom[:] = [[[0, 9], [1, 2]]]
    values[:] = 3
    generation[:] = 5
    second = contact_pair_events(geom, [2], values, generation, .25, first)
    assert first.generation == (4,)
    assert first.events[0][0] == (4, (0, 9), 'start', .5, 1, 1)
    assert second.events[0] == (
        (4, (0, 9), 'end', .5, 0, 1), (4, (2, 4), 'end', .5, 0, 2),
        (5, (0, 9), 'start', .25, 3, 3), (5, (1, 2), 'start', .25, 3, 3),
    )
    empty = contact_pair_events(geom[:, :0], [0], values[:, :0], generation, .25, second)
    assert empty.events[0] == ((5, (0, 9), 'end', .25, 0, 3), (5, (1, 2), 'end', .25, 0, 3))


@pytest.mark.parametrize(('field', 'bad'), [
    ('contact_geom', [[1, 2]]), ('contact_geom', [[[1., 2.]]]),
    ('contact_geom', [[[-1, 2]]]), ('contact_geom', [[[2, 2]]]),
    ('ncon', [2]), ('ncon', [-1]), ('ncon', [True]), ('ncon', [[1]]),
    ('generation', [0]), ('generation', [-1]), ('generation', [1.]), ('generation', [1, 2]),
    ('normal_impulse', [[-1.]]), ('normal_impulse', [[np.nan]]), ('normal_impulse', [[np.inf]]),
    ('normal_impulse', [[1]]), ('normal_impulse', [1.]), ('normal_impulse', np.ones((1, 1), np.float32)),
    ('dt', 0), ('dt', -1), ('dt', np.inf), ('dt', np.nan), ('dt', True), ('dt', [.1]),
])
def test_invalid_frame(field, bad):
    inputs = dict(contact_geom=[[[1, 2]]], ncon=[1], normal_impulse=[[1.]], generation=[1], dt=.25)
    previous = contact_pair_events(**inputs)
    with pytest.raises(ValueError):
        contact_pair_events(**{**inputs, field: bad}, previous=previous)
    assert contact_pair_events(**inputs, previous=previous).events == (((1, (1, 2), 'stay', .5, 1, 2),),)


FULL = ((7, 2, .3), (1, 3, .8), (2, 8, .4), (5, 1, .2))
WIDE = 2**63 + 2**43
CASES = {
    'points': (1, (FULL, ((2, 7, .1), (7, 2, .4), (2, 7, .3)), ((7, 2, 0.),))),
    'reorder': (7, (FULL, FULL[::-1], FULL[1:] + FULL[:1])),
    'swap': (1, (FULL, tuple((second, first, value) for first, second, value in FULL))),
    'recontact': (7, (FULL, ((1, 3, .2),), FULL, (), FULL)),
    'empty': (1, ((), FULL, (), (), ())),
    'reset': (7, (FULL, FULL, FULL[::-1], FULL)),
    'wide': (1, (((WIDE, 1, .1), (1, WIDE + 1, .2), (2**24 + 1, 2**24, .3)),
                 ((WIDE + 1, 1, .5), (WIDE, 1, .4), (2**24, 2**24 + 1, .9)))),
    'tail': (129, (FULL, FULL[::-1], (), FULL)),
}


def _inputs(case, frame):
    nenv, sequence = CASES[case]
    geom = np.full((nenv, 4, 2), 2**64 - 1, np.uint64)
    values = np.full((nenv, 4), np.nan, np.float32)
    counts = np.zeros(nenv, np.int32)
    generation = np.full(nenv, WIDE if case == 'wide' else 2, np.uint64)
    if case == 'reset':
        generation[::2] += frame
    for env in range(nenv):
        points = sequence[frame]
        if case == 'tail':
            points = sequence[(frame + env % 3) % len(sequence)][:env % 5]
            generation[env] += frame if env % 3 == 0 else 0
        counts[env] = len(points)
        for slot, (first, second, value) in enumerate(points):
            geom[env, slot] = first + env, second + env
            values[env, slot] = value * (env + 1)
    return geom, counts, values, generation, np.float32(.013 * (1 + frame))


def _kernel_check(case, run, record_property):
    expected = actual = None
    ages = {}
    peak = 0.
    for frame in range(len(CASES[case][1])):
        args = _inputs(case, frame)
        expected = reference(*args, expected)
        actual = run(args, actual)
        assert actual.generation == expected.generation and actual.dtype == expected.dtype == np.float32
        for env, (row, want) in enumerate(zip(actual.events, expected.events, strict=True)):
            assert len(row) == len(want)
            for event, target in zip(row, want, strict=True):
                assert event[:3] == target[:3], (case, frame, env, event, target)
                identity = env, *target[:2]
                if target.phase == 'start':
                    ages[identity] = 1
                elif target.phase == 'stay':
                    ages[identity] += 1
                steps = ages[identity]
                for value, ref, rounds in zip(event[3:], target[3:], (steps, 1, steps), strict=True):
                    assert type(value) is np.float32
                    if ref == 0 or not np.isfinite(ref):
                        assert value == ref
                    else:
                        limit = 16 * float(np.finfo(np.float32).eps) * rounds * (abs(float(ref)) + 1)
                        ratio = abs(float(value) - float(ref)) / limit
                        assert ratio <= 1, (case, frame, env, event, target)
                        peak = max(peak, ratio)
    record_property('max_error_ratio', peak)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki_frames(case, record_property):
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    def run(args, previous):
        spec, data = device.bind(*args, previous)
        with patch('neuron_sim.contact.core.contact_pair_events.reference.contact_pair_events',
                   side_effect=AssertionError('NumPy reference called')):
            result = launcher.run_segment(spec, data, device.BINDING.segment, device='sim')
        info = launcher.last_run()
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('contact_pair_events', 'kernel')
        assert info['instructions']['DMA'] == 4 * ((data.nenv + 127) // 128)
        return _decode(args, result.events)

    _kernel_check(case, run, record_property)


def _decode(args, events):
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    assert events.dtype == np.float32
    phases = events[:, 9]
    assert np.isin(phases, (0, 1, 2, 3)).all()
    assert not ((phases[:, :-1] == 0) & (phases[:, 1:] != 0)).any()
    assert (events.transpose(0, 2, 1)[phases == 0] == 0).all()
    return device.unpack(args[3], events)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.core.contact_pair_events import kernel as device
    from tests.support import compiled as compiled_support

    folder = tmp_path_factory.mktemp('pair_events')
    spec, data = device.bind(*_inputs('points', 0), history_slots=8)
    kernel = device.build(spec)
    initial = next(kernel.batches(data))
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(kernel.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA'] == 4
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    output = work / 'value_output_0-birsim.npy'

    def replay(batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=60)
        return np.load(output)

    np.testing.assert_array_equal(replay(initial), first, strict=True)

    def run(args, previous):
        layout, bound = device.bind(*args, previous, history_slots=spec.history)
        assert layout == spec
        parts = [replay(batch) for batch in kernel.batches(bound)]
        return _decode(args, np.concatenate(parts)[:bound.nenv, 0])

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2_frames(case, compiled, record_property):
    _kernel_check(case, compiled, record_property)


@pytest.mark.simulator
def test_nki_capacity():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    args = _inputs('points', 0)
    previous = device.contact_pair_events(*args)
    with pytest.raises(_conv.CapacityError, match='history'):
        device.bind(*args, previous, history_slots=3)
    with pytest.raises(_conv.CapacityError):
        device.build(device.EventSpec(4096, 1))
    with pytest.raises(ValueError, match='capacity'):
        device.bind(args[0], [5], *args[2:])
    empty = (args[0][:, :0], [0], args[2][:, :0], *args[3:])
    for prior in (previous, None):
        assert device.contact_pair_events(*empty, prior) == reference(*empty, prior)


@pytest.mark.simulator
def test_nki_group_lanes():
    from neuron_sim.contact.core.contact_pair_events import kernel as device

    args = _inputs('tail', 0)
    spec, data = device.bind(*args)
    kernel = device.build(spec, G=2)
    assert kernel is device.build(spec, G=2)
    assert device.unpack(args[3], kernel.simulate(data).events) == reference(*args)
