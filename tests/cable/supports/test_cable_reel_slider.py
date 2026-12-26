"""Closed forms and a scalar, edge-by-edge replay of slider motion.

The kernel cases execute both device paths against independent reference frames.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_reel_slider import static as ports
from neuron_sim.cable.supports.cable_reel_slider import reference as reel
from neuron_sim.cable.supports.cable_reel_slider import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

EPS = 16 * np.finfo(np.float32).eps


def chain(dtype):
    points = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]]], dtype)
    return dict(material=[[2, 4, 5, 7, 8]], position=points, velocity=np.zeros_like(points),
                length=6, reel_speed=0, arc_length=[[2.5]], relative_speed=0, slider_velocity=0,
                mass=2, external_force=0, dt=0.5)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_ports(dtype):
    assert ports.BINDING is reel.BINDING and ports.STAGES == ()
    assert tuple(inspect.signature(reel.run).parameters) == ports.BINDING.reads
    result = reel.run(**chain(dtype))
    assert result._fields == ports.BINDING.writes
    for name, value in result._asdict().items():
        expected = bool if name in ('active', 'released', 'stopped') else (
            np.int32 if name in ('segment', 'next_segment') else dtype)
        assert value.dtype == expected and value.shape[0] == 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('address,slot,weight', [(2, 0, 0), (4, 1, 0), (5, 1, 1), (4.25, 1, 0.25)])
def test_cut_knots(dtype, address, slot, weight):
    result = reel.run(**(chain(dtype) | dict(reel_speed=-6, arc_length=[[address]])))
    np.testing.assert_array_equal(result.length, [3])
    np.testing.assert_array_equal(result.segment, [[slot]])
    np.testing.assert_array_equal(result.fraction, [[weight]])
    np.testing.assert_array_equal(result.next_segment, [[slot]])
    np.testing.assert_array_equal(result.next_fraction, [[weight]])
    np.testing.assert_array_equal(result.node_impulse, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_partial_reel_shared_load(dtype):
    args = chain(dtype)
    args['velocity'][0, 2] = [4, 2, 0]
    args['velocity'][0, 3] = [9, 9, 9]
    result = reel.run(**(args | dict(reel_speed=-4, arc_length=[[5.25, 5.5]], fixed=np.arange(5) == 3,
                                    slider_velocity=[[[3, 1.5, 0], [2, 1, 0]]], external_force=[4, 2, 0])))
    np.testing.assert_array_equal(result.fraction, [[.25, .5]])
    np.testing.assert_array_equal(result.slider_velocity, [[[3, 1.5, 0], [2, 1, 0]]])
    np.testing.assert_array_equal(result.node_impulse[0, 2], [2.5, 1.25, 0])
    np.testing.assert_array_equal(result.fixed_impulse[0, 3], [1.5, .75, 0])
    np.testing.assert_array_equal(result.node_impulse[0, 3:], 0)
    np.testing.assert_array_equal(result.support_impulse, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,arc,slot,fraction', [(6, 7.25, 3, .25), (8, 8, 3, 1), (-.5, 2, 0, 0)])
def test_multi_edge_and_stop(dtype, speed, arc, slot, fraction):
    result = reel.run(**(chain(dtype) | dict(relative_speed=speed, slider_velocity=[speed, 0, 0])))
    np.testing.assert_array_equal(result.next_segment, [[slot]])
    np.testing.assert_array_equal(result.next_fraction, [[fraction]])
    np.testing.assert_array_equal(result.arc_length, [[arc]])
    stop = arc in (2, 8)
    np.testing.assert_array_equal(result.stopped, [[stop]])
    np.testing.assert_array_equal(result.support_impulse, [[[2 * speed if stop else 0, 0, 0]]])
    np.testing.assert_array_equal(result.relative_speed, [[0 if stop else speed]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reverse_crossing(dtype):
    result = reel.run(**(chain(dtype) | dict(arc_length=[[7.75]], relative_speed=-7, slider_velocity=[-7, 0, 0])))
    np.testing.assert_array_equal(result.segment, [[3]])
    np.testing.assert_array_equal(result.next_segment, [[0]])
    np.testing.assert_array_equal(result.next_fraction, [[.25]])
    np.testing.assert_array_equal(result.arc_length, [[2.5]])
    np.testing.assert_array_equal(result.node_impulse, 0)
    np.testing.assert_array_equal(result.support_impulse, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_turn_and_brake(dtype):
    result = reel.run(**(chain(dtype) | dict(reel_speed=-6, relative_speed=3, slider_velocity=[3, 0, 0],
                                            external_force=[4, 0, 2])))
    np.testing.assert_array_equal(result.stopped, True)
    np.testing.assert_array_equal(result.arc_length, [[5]])
    np.testing.assert_array_equal(result.slider_velocity, 0)
    np.testing.assert_array_equal(result.support_impulse, [[[0, 8, 0]]])
    np.testing.assert_array_equal(result.node_impulse[0], [[0, 0, .75], [0, 0, .25], [8, -8, 0],
                                                          [0, 0, 0], [0, 0, 0]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capture_release_and_regrid(dtype):
    args = chain(dtype) | dict(arc_length=[[5.5]], relative_speed=1, slider_velocity=[2, 0, 1],
                               external_force=[0, 2, 0], reel_speed=-20)
    first = reel.run(**args)
    np.testing.assert_array_equal(first.actual_change, [-6])
    np.testing.assert_array_equal(first.arc_length, [[5.5]])
    np.testing.assert_array_equal(first.segment, -1)
    np.testing.assert_array_equal(first.slider_velocity, 0)
    np.testing.assert_array_equal(first.node_impulse, 0)
    np.testing.assert_array_equal(first.support_impulse, [[[4, 1, 2]]])
    args['velocity'][:] = [0, 1, 0]
    second = reel.run(**(args | dict(material=[[2, 3, 4, 5, 8]], length=first.length, reel_speed=20,
                                    arc_length=first.arc_length, relative_speed=first.relative_speed,
                                    slider_velocity=first.slider_velocity)))
    np.testing.assert_array_equal(second.actual_change, [6])
    np.testing.assert_array_equal(second.released, True)
    np.testing.assert_array_equal(second.segment, [[3]])
    np.testing.assert_array_equal(second.fraction, [[dtype(1 / 6)]])
    np.testing.assert_array_equal(second.support_impulse, [[[0, -2, 0]]])
    np.testing.assert_array_equal(second.slider_velocity, [[[0, 1, 0]]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_collapsed_slack(dtype):
    args = chain(dtype)
    args['position'][:] = 0
    result = reel.run(**(args | dict(relative_speed=2, slider_velocity=[2, 0, 0], external_force=[0, 4, 0])))
    np.testing.assert_array_equal(result.arc_length, [[2.5]])
    np.testing.assert_array_equal(result.relative_speed, 0)
    np.testing.assert_array_equal(result.node_impulse[0, :2], [[3, 1.5, 0], [1, .5, 0]])
    np.testing.assert_array_equal(result.slider_velocity, 0)


def reference(data, row):
    marks, points, motion, length, drive, arcs, speeds, previous, masses, forces, step, fixed = (
        np.array(data[name][row], np.float64) for name in ports.BINDING.reads)
    motion[fixed.astype(bool)] = 0
    new = min(max(length + drive * step, 0), marks[-1] - marks[0])
    end = marks[0] + new
    knots = [mark for mark in marks if mark < end] + [end]
    edges = np.diff(points[:len(knots)], axis=0)
    sizes = [np.sqrt(edge @ edge) for edge in edges]
    loads = np.zeros_like(points)
    magnitude = np.zeros_like(points)
    records = []

    def find(address):
        for index, upper in enumerate(knots[1:]):
            if address < upper or upper == end:
                return index, (address - knots[index]) / (upper - knots[index])
        raise AssertionError('address outside span')

    for arc, speed, old, mass, force in zip(arcs, speeds, previous, masses, forces, strict=True):
        incoming = mass * old + step * force
        zero = np.zeros(3)
        if arc > end or new == 0:
            records.append((False, False, -1, 0, zero, arc, 0, -1, 0, points[len(knots)-1], zero, False, incoming))
            continue
        released = length == 0 or arc > marks[0] + length
        start, weight = find(arc)
        drift = motion[start] + weight * (motion[start + 1] - motion[start])
        axis = edges[start] / sizes[start]
        initial = drift + (0 if released else speed) * axis
        free = initial + force * step / mass
        trial = (0 if released else speed) + (force @ axis) * step / mass
        travel = abs(trial) * step
        sign = 1 if trial > 0 else -1
        slot, ratio = start, weight
        stop = False
        while travel > 0:
            boundary = knots[slot + int(sign > 0)]
            remaining = (1 - ratio if sign > 0 else ratio) * sizes[slot]
            if travel < remaining:
                ratio += sign * travel / sizes[slot]
                arc = knots[slot] + ratio * (knots[slot + 1] - knots[slot])
                break
            travel -= remaining
            arc = boundary
            slot += sign
            stop = not 0 <= slot < len(edges)
            if stop or travel == 0:
                slot, ratio = find(arc)
                break
            ratio = 0 if sign > 0 else 1
        dest = slot
        carrier = motion[dest] + ratio * (motion[dest + 1] - motion[dest])
        direction = edges[dest] / sizes[dest]
        point = points[dest] + ratio * edges[dest]
        final = carrier + (0 if stop else trial) * direction
        support = mass * (old - initial) if released else zero
        before = mass * (free - drift - trial * axis) if released else incoming - mass * (drift + trial * axis)
        if stop:
            support = support + mass * trial * direction
        after = incoming - mass * final - support - before
        for node, blend, impulse in ((start, weight, before), (dest, ratio, after)):
            loads[node] += impulse - blend * impulse
            loads[node + 1] += blend * impulse
            magnitude[node] += abs((1 - blend) * impulse)
            magnitude[node + 1] += abs(blend * impulse)
        records.append((True, released, start, weight, drift, arc, 0 if stop else trial, dest, ratio,
                        point, final, stop, support))
    fields = list(zip(*records, strict=True))
    result = (new, new - length, *fields[:-1], loads * (1 - fixed[:, None]), loads * fixed[:, None], fields[-1])
    return result, magnitude


def check(actual, expected, dtype, scale):
    if actual.dtype.kind != 'f':
        np.testing.assert_array_equal(actual, expected)
        return
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.max(ratio) <= 1, (np.max(ratio), np.unravel_index(np.argmax(ratio), ratio.shape))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_frames(dtype, count):
    rng = np.random.default_rng(51051)
    shape = (count, 6)
    vectors = (*shape, 3)
    points = np.array([[0, 0, 0], [.75, 0, 0], [.75, 1, 0], [.75, 1, .75], [1.5, 2, .75]], dtype)
    data = dict(material=np.tile(np.array([0, 1, 2, 3.5, 5], dtype), (count, 1)),
                position=np.tile(points, (count, 1, 1)), velocity=rng.uniform(-.2, .2, (count, 5, 3)).astype(dtype),
                length=np.full(count, 4.5, dtype), reel_speed=rng.uniform(-5, -2, count).astype(dtype),
                arc_length=rng.uniform(.05, 4.45, shape).astype(dtype),
                relative_speed=rng.uniform(-4, 4, shape).astype(dtype),
                slider_velocity=rng.uniform(-.5, .5, vectors).astype(dtype),
                mass=rng.uniform(.5, 1.5, shape).astype(dtype),
                external_force=rng.uniform(-1, 1, vectors).astype(dtype), dt=np.full(count, .25, dtype),
                fixed=rng.random((count, 5)) < .3)
    for frame in range(2):
        saved = {name: value.copy() for name, value in data.items()}
        result = reel.run(**data)
        for name, value in saved.items():
            np.testing.assert_array_equal(data[name], value)
        rows, scales = zip(*(reference(saved, row) for row in range(count)), strict=True)
        for name, actual, values in zip(result._fields, result, zip(*rows, strict=True), strict=True):
            scale = np.asarray(scales) if name in ('node_impulse', 'fixed_impulse') else None
            check(actual, np.asarray(values), dtype, scale)
        mass = data['mass'].astype(float)[..., None]
        terms = [mass * data['slider_velocity'], data['dt'].astype(float)[:, None, None] * data['external_force'],
                 -mass * result.slider_velocity, -result.node_impulse.astype(float),
                 -result.fixed_impulse.astype(float), -result.support_impulse.astype(float)]
        balance = sum(term.sum(axis=1) for term in terms)
        magnitude = sum(abs(term).sum(axis=1) for term in terms)
        assert np.all(abs(balance) <= 16 * np.finfo(dtype).eps * (1 + magnitude))
        if frame == 0:
            for name in ('length', 'arc_length', 'relative_speed', 'slider_velocity'):
                data[name] = getattr(result, name)
            data['reel_speed'] *= -1
            data['material'][:, 1:4] = [.75, 1.75, 3]
            data['external_force'] *= -.5


def _case(name):
    points = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 1]]], np.float32)
    data = dict(material=[2, 4, 5, 7, 8], position=points, velocity=np.zeros_like(points), length=6,
                reel_speed=0, arc_length=[[2.5, 7.75]], relative_speed=[6, -7], slider_velocity=[1, 2, -1],
                mass=2, external_force=[0, 0, 0], dt=.5, fixed=[True, False, False, True, False])
    if name == 'cross':
        return data
    if name == 'unloaded':
        return data | dict(arc_length=[[]], relative_speed=0, reel_speed=-3)
    if name == 'knots':
        return data | dict(reel_speed=-6, arc_length=[[2, 4, 5, 5.25]], relative_speed=0)
    if name == 'brake':
        return data | dict(reel_speed=-6, arc_length=[[2.5, 4.5]], relative_speed=[3, -4], external_force=[4, 0, 2])
    if name == 'shared':
        data['velocity'][0, 2:4] = [[4, 2, 0], [9, 9, 9]]
        return data | dict(reel_speed=-4, arc_length=[[5.25, 5.5]], relative_speed=0,
                           slider_velocity=[[3, 1.5, 0], [2, 1, 0]], external_force=[4, 2, 0])
    if name == 'collapsed':
        points[:, 1] = points[:, 0]
        points[:, 3] = points[:, 2]
        return data | dict(external_force=[2, 1, 0], relative_speed=[1, -2.5])
    if name == 'rewind':
        return data | dict(reel_speed=-20, arc_length=[[2, 5.5]], external_force=[0, 2, 0])
    if name == 'arrival':
        return data | dict(material=[-1, 1], position=points[:, :2], velocity=points[:, :2], length=2,
                           arc_length=[[-1, 1]], relative_speed=[2, -2], fixed=False)
    assert name in ('varying', 'two_frames')
    count = 129 if name == 'two_frames' else 7
    rng = np.random.default_rng(151)
    shape = (count, 6)
    points = np.tile(points, (count, 1, 1))
    points[:, -1] = [1.75, 2, 1]
    return data | dict(position=points, velocity=rng.uniform(-.2, .2, points.shape).astype(np.float32),
                       length=np.linspace(3.25, 6, count), reel_speed=rng.uniform(-5, 2, count),
                       dt=rng.uniform(.125, .375, count), arc_length=rng.uniform(2, 8, shape),
                       relative_speed=rng.uniform(-4, 4, shape), mass=rng.uniform(.5, 1.5, shape),
                       slider_velocity=rng.uniform(-.5, .5, (*shape, 3)),
                       external_force=rng.uniform(-1, 1, (*shape, 3)),
                       fixed=rng.random((count, 5)) < .3)


def _compiled(inputs, folder):
    from nki import _config

    from neuron_sim.cable.supports.cable_reel_slider import kernel as cable
    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    data = cable._pack(**inputs)
    kernel = cable.build(data.position.shape[1], data.arc_length.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        stats = resources(artifacts)
        assert '--target trn2' in (artifacts / 'log-neuron-cc.txt').read_text()
        assert Path(neff).stat().st_size > 0 and stats['instructions']['Vector'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    results = {}
    for name, parts in zip(kernel.output_names, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        physical = np.concatenate(parts)[:data.nenv]
        assert physical.dtype == (np.int32 if host.dtype == bool else host.dtype)
        if host.dtype == bool:
            assert np.isin(physical, [0, 1]).all()
        results[name] = physical.reshape(host.shape).astype(host.dtype, copy=False)
    for name in set(kernel.writes) - results.keys():
        assert getattr(data, name).size == 0
        results[name] = getattr(data, name)
    return cable.CableReelSlider(**results)


def _compare(actual, expected):
    assert actual._fields == expected._fields == numpy_ref.BINDING.writes
    worst = (0., '')
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        assert got.dtype == want.dtype and got.shape == want.shape, name
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all() and np.isfinite(want).all()
        ratio = abs(got.astype(float) - want) / (EPS * (1 + abs(want.astype(float))))
        maximum = ratio.max(initial=0.)
        worst = max(worst, (float(maximum), name))
        assert maximum <= 1, (name, maximum, np.unravel_index(ratio.argmax(), ratio.shape))


def _check(actual, expected, inputs):
    from neuron_sim.cable.supports.cable_reel_slider import kernel as cable

    _compare(actual, expected)
    fixed = np.broadcast_to(inputs['fixed'], actual.node_impulse.shape[:2])
    np.testing.assert_array_equal(actual.node_impulse[fixed], 0)
    np.testing.assert_array_equal(actual.fixed_impulse[~fixed], 0)
    np.testing.assert_array_equal(actual.relative_speed[expected.stopped], 0)
    np.testing.assert_array_equal(actual.slider_velocity[~expected.active], 0)
    locked = ~expected.active | expected.stopped
    np.testing.assert_array_equal(actual.arc_length[locked], expected.arc_length[locked])
    np.testing.assert_array_equal(actual.slider_position[locked], expected.slider_position[locked])
    packed = cable._pack(**inputs)
    parked = ~expected.active
    np.testing.assert_array_equal(actual.arc_length[parked].view(np.uint32), packed.arc_length[parked].view(np.uint32))
    mass = packed.mass.astype(float)[..., None]
    terms = [mass * packed.slider_velocity, packed.dt.astype(float)[:, None, None] * packed.external_force,
             -mass * actual.slider_velocity, -actual.node_impulse.astype(float), -actual.fixed_impulse.astype(float),
             -actual.support_impulse.astype(float)]
    balance = sum(term.sum(axis=1) for term in terms)
    scale = sum(abs(term).sum(axis=1) for term in terms)
    assert np.all(abs(balance) <= EPS * (1 + scale))


def _next(inputs, result):
    feedback = {name: getattr(result, name) for name in ('length', 'arc_length', 'relative_speed', 'slider_velocity')}
    return inputs | feedback | dict(material=[2, 3, 4, 5, 8], reel_speed=-inputs['reel_speed'],
                                    velocity=inputs['velocity'] + np.float32(.125))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['cross', 'knots', 'brake', 'shared', 'collapsed', 'rewind', 'arrival',
                                  'varying', 'two_frames', 'unloaded'])
def test_reel(level, case, tmp_path):
    from neuron_sim.cable.supports.cable_reel_slider import kernel as cable
    from tests.support.kernel_contract_checks import simulator_only

    assert cable.BINDING is numpy_ref.BINDING
    inputs = reference = _case(case)
    for frame in range(2 if case in ('rewind', 'two_frames') else 1):
        expected = numpy_ref.run(**inputs)
        trajectory = numpy_ref.run(**reference) if frame else expected
        if level == 'nki':
            with simulator_only():
                actual = cable.run(**inputs)
        else:
            actual = _compiled(inputs, tmp_path / str(frame))
        _check(actual, expected, inputs)
        if frame:
            _compare(actual, trajectory)
        if case == 'cross':
            np.testing.assert_array_equal(actual.segment, [[0, 3]])
            np.testing.assert_array_equal(actual.next_segment, [[3, 0]])
        if case == 'shared':
            np.testing.assert_array_equal(actual.node_impulse[0, 2], [2.5, 1.25, 0])
            np.testing.assert_array_equal(actual.fixed_impulse[0, 3], [1.5, .75, 0])
        if case == 'rewind':
            np.testing.assert_array_equal(actual.released, bool(frame))
        if frame == 0 and case in ('rewind', 'two_frames'):
            inputs, reference = _next(inputs, actual), _next(reference, trajectory)
