"""Closed-form sweeps and independent world momentum balances.

The kernel cases run both device paths against independent float32 reference histories.
"""

import inspect
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as exact

from neuron_sim.cable.supports.cable_reel_handoff.static import BINDING, STATE
from neuron_sim.cable.supports.cable_reel_handoff import reference as reel
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.cable.supports.cable_reel_handoff import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype):
    return dict(mass_id=[[71]], end=0, held=False, arc_length=np.array([[11]], dtype),
                position=[3, 0, 0], velocity=[1, 0, 0], interval=[10, 20], mass=2, relative_speed=0,
                actual_change=[-4, 0], endpoint_position=[[9, 0, 0], [13, 0, 0]],
                endpoint_velocity=[[-0.5, 0, 0], [3, 0, 0]], cable_force=[4, 0, 0], external_force=[2, 0, 0], dt=2)


def test_binding():
    assert reel.BINDING is BINDING
    assert BINDING.segment == 'cable_reel_handoff'
    assert tuple(inspect.signature(reel.run).parameters) == BINDING.reads
    assert reel.CableReelHandoff._fields == BINDING.writes
    assert BINDING.reads[:len(STATE)] == BINDING.writes[:len(STATE)] == STATE


@pytest.mark.parametrize(('gap', 'change', 'slide', 'time', 'hit', 'remaining', 'unused'), [
    (1, -4, 0, 0.5, True, 0, 3),
    (4, -4, 0, 2, True, 0, 0),
    (5, -4, 0, 2, False, 1, 0),
    (1, 2, 0, 2, False, 3, 0),
    (0, -2, 0, 0, True, 0, 2),
    (0, 0, 0, 2, False, 0, 0),
    (2, 0, -2, 1, True, 0, 0),
    (2, -4, 2, 2, False, 2, 0),
    (2, 2, -3, 1, True, 0, 0),
])
def test_reference_sweep(dtype, gap, change, slide, time, hit, remaining, unused):
    data = inputs(dtype)
    data.update(arc_length=np.array([[10 + gap]], dtype), relative_speed=slide, actual_change=[change, 0])
    result = reel.run(**data)
    exact(result.captured, [[hit]])
    exact(result.held, [[hit]])
    exact(result.interval, [[10 - change, 20]])
    exact(result.arc_length, [[10 - change + remaining]])
    exact(result.remaining, [[remaining]])
    exact(result.unused_travel, [[unused]])
    exact(result.active_time, [[time]])
    exact(result.position, [[[9 if hit else 11, 0, 0]]])
    exact(result.velocity, [[[-0.5 if hit else 7, 0, 0]]])
    exact(result.cable_reaction, [[[-2 * time, 0, 0]]])
    exact(result.received_impulse, [[[3 + 6 * time if hit else 0, 0, 0]]])
    exact(result.holding_impulse, [[[4 - 2 * time, 0, 0]]])
    exact(result.support_reaction, [[[(7 + 4 * time) / 2 if hit else 0, 0, 0], [0, 0, 0]]])
    exact(result.release_impulse, 0)


def test_reverse_hold_release_recapture(dtype):
    data = inputs(dtype)
    first = reel.run(**data)
    data.update({name: getattr(first, name) for name in STATE})
    data.update(actual_change=[2, 0], endpoint_position=[5, 4, 3], endpoint_velocity=[1, -2, 1])
    second = reel.run(**data)
    exact(second.mass_id, [[71]])
    exact(second.held, True)
    exact(second.captured, False)
    exact(second.arc_length, [[12]])
    exact(second.position, [[[5, 4, 3]]])
    exact(second.velocity, [[[1, -2, 1]]])
    exact(second.received_impulse, 0)
    exact(second.cable_reaction, 0)
    exact(second.active_time, 0)
    exact(second.holding_impulse, [[[1, 4, -2]]])
    exact(second.support_reaction, [[[0.5, 2, -1], [0, 0, 0]]])
    data.update({name: getattr(second, name) for name in STATE})
    third = reel.run(**data, release=True, release_arc=13, release_position=[0, 1, 2], release_velocity=[-1, 0, 2])
    exact(third.held, False)
    exact(third.remaining, [[3]])
    exact(third.position, [[[4, 1, 6]]])
    exact(third.velocity, [[[5, 0, 2]]])
    exact(third.release_impulse, [[[4, -4, -2]]])
    exact(third.support_reaction, [[[2, -2, -1], [0, 0, 0]]])
    data.update({name: getattr(third, name) for name in STATE})
    data.update(actual_change=[-4, 0])
    fourth = reel.run(**data)
    exact(fourth.captured, True)
    exact(fourth.active_time, [[1.5]])
    exact(fourth.received_impulse, [[[17, 4, 2]]])
    exact(fourth.release_impulse, 0)
    exact(first.interval, [[14, 20]])
    exact(first.arc_length, [[14]])


def test_clipped_drive_two_captures(dtype):
    nodes = np.array([[[0, 0, 0], [5, 0, 0], [10, 0, 0]]], dtype)
    drum = cable_winch.run(nodes, np.zeros_like(nodes), 0, [[0, 1], [1, 2]], 5, [0, -4], 3, 5, 0, 2, 1)
    exact(drum.actual_change, [[0, -2]])
    data = inputs(dtype)
    data.update(mass_id=[71, 8], end=1, arc_length=np.array([[19, 17]], dtype), external_force=0,
                actual_change=drum.actual_change, endpoint_velocity=[-1, 0, 0])
    first = reel.run(**data)
    exact(first.held, [[True, False]])
    exact(first.active_time, [[1, 2]])
    exact(first.received_impulse, [[[8, 0, 0], [0, 0, 0]]])
    exact(first.support_reaction, [[[0, 0, 0], [4, 0, 0]]])
    second = reel.run(*first[:len(STATE)], **{key: value for key, value in data.items() if key not in STATE})
    exact(second.mass_id, [[71, 8]])
    exact(second.held, True)
    exact(second.captured, [[False, True]])
    exact(second.active_time, [[0, 1]])
    exact(second.unused_travel, [[2, 1]])
    exact(second.received_impulse, [[[0, 0, 0], [16, 0, 0]]])
    exact(second.cable_reaction, [[[0, 0, 0], [-2, 0, 0]]])
    exact(second.support_reaction, [[[0, 0, 0], [8, 0, 0]]])


def test_zero_time(dtype):
    data = inputs(dtype)
    data.update(dt=0, actual_change=0, mass_id=[2, 7], held=[True, False], arc_length=np.array([[10, 13]], dtype))
    result = reel.run(**data)
    exact(result.held, [[True, False]])
    exact(result.position, [[[3, 0, 0], [3, 0, 0]]])
    exact(result.velocity, [[[1, 0, 0], [1, 0, 0]]])
    for field in result[7:]:
        if field is not result.remaining:
            exact(field, 0)
    exact(result.remaining, [[0, 3]])


@pytest.mark.parametrize('bad', [dict(mass_id=[4, 4]), dict(end=2), dict(mass=0), dict(dt=-1),
                                 dict(actual_change=[-6, -5]), dict(release=True), dict(held=True, release=True),
                                 dict(relative_speed=10), dict(cable_force=np.nan)])
def test_invalid(dtype, bad):
    data = inputs(dtype)
    data.update(arc_length=np.array([[11, 12]], dtype), mass_id=[4, 9])
    data.update(bad)
    with pytest.raises(ValueError):
        reel.run(**data)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_moving_supports(dtype, count):
    rng = np.random.default_rng(5601)
    shape = (count, 5)

    def sample(low=-1, high=1, size=(*shape, 3)):
        return rng.uniform(low, high, size).astype(dtype)

    ids = np.stack([rng.permutation([31, 2, 89, 6, 13]) for _ in range(count)])
    end = np.broadcast_to([1, 0, 1, 0, 1], shape)
    arc = np.broadcast_to(np.array([8, 1, 9, 5.5, 4.5], dtype), shape)
    support = sample(size=(count, 2, 3))
    speed = sample(size=support.shape)
    dt = sample(0.5, 1.5, count)
    change = sample(-4, -3, (count, 2))
    mass = sample(1, 2, shape)
    slide = sample(-0.25, 0.25, shape)
    position, velocity, force, external = (sample() for _ in range(4))
    result = reel.run(ids, end, False, arc, position, velocity, [0, 10], mass, slide, change, support, speed,
                      force, external, dt)
    exact(result.mass_id, ids)
    exact(result.end, end)
    exact(result.release_impulse, 0)
    for value in result[3:]:
        if value.dtype != bool:
            assert value.dtype == dtype
    ratios = {}

    def check(name, actual, expected, scale=None):
        bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
        ratio = np.max(np.abs(np.float64(actual) - expected) / bound)
        assert ratio <= 1, (name, actual, expected, ratio)
        ratios[name] = max(ratios.get(name, 0), float(ratio))

    for row in range(count):
        step = float(dt[row])
        limits = [-float(change[row, 0]), 10 + float(change[row, 1])]
        check('interval', result.interval[row], limits)
        loads = np.zeros((2, 3))
        scales = np.zeros_like(loads)
        for slot, side in enumerate(end[row]):
            index = row, slot
            start = float(arc[index])
            rate = float(slide[index])
            boundary = 10 * side
            meet = (start - boundary) / ((limits[side] - boundary) / step - rate)
            hit = meet <= step
            duration = min(step, meet)
            exact(result.held[index], hit)
            exact(result.captured[index], hit)
            check('time', result.active_time[index], duration)
            finish = limits[side] if hit else start + rate * step
            check('arc', result.arc_length[index], finish)
            check('remaining', result.remaining[index], abs(finish - limits[side]))
            check('unused', result.unused_travel[index], (step - duration) * abs(change[row, side]) / step)
            weight = float(mass[index])
            initial = weight * velocity[index].astype(float)
            pull = force[index].astype(float) * duration
            applied = external[index].astype(float)
            target = weight * speed[row, side].astype(float)
            if hit:
                exact(result.position[index], support[row, side])
                exact(result.velocity[index], speed[row, side])
                impact = initial + pull + applied * duration - target
                check('impact', result.received_impulse[index], impact)
                check('holding', result.holding_impulse[index], applied * (step - duration))
                terms = np.stack([initial, pull, applied * step, -target]) / step
                loads[side] += terms.sum(axis=0)
                scales[side] += np.abs(terms).sum(axis=0)
            else:
                exact(result.received_impulse[index], 0)
                exact(result.holding_impulse[index], 0)
                final = (initial + pull + applied * step) / weight
                check('velocity', result.velocity[index], final)
                check('position', result.position[index], position[index] + (initial / weight + final) * step / 2)
            check('cable', result.cable_reaction[index], -pull / step)
        check('support', result.support_reaction[row], loads, scales)


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.cable.supports.cable_reel_handoff import kernel as reel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernels = {}
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def execute(inputs):
        data = reel._pack(**inputs)
        count = data.arc_length.shape[1]
        if count not in kernels:
            kernels[count] = reel.build(count)
        kernel = kernels[count]
        assert reel.BINDING is BINDING and (kernel.reads, kernel.writes) == (BINDING.reads, BINDING.writes)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate(data)
            return reel.CableReelHandoff(*(getattr(result, name) for name in kernel.writes))
        chunks = []
        for batch in kernel.batches(data):
            folder = tmp_path_factory.mktemp('reel')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                path, outputs = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
            stats = resources(folder)
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            assert Path(path).stat().st_size == stats['neff_bytes'] > 0
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert stats['instructions']['Vector'] > 0
            chunks.append(outputs)
        assert len(chunks) == (data.nenv + 127) // 128
        values = []
        for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            raw = np.concatenate(parts)[:data.nenv]
            assert raw.dtype == (np.int32 if host.dtype == bool else host.dtype)
            if host.dtype == bool:
                assert np.isin(raw, (0, 1)).all()
            values.append(raw.reshape(host.shape).astype(host.dtype, copy=False))
        return reel.CableReelHandoff(*values)

    return execute


def check(actual, expected, inputs):
    assert actual._fields == expected._fields == BINDING.writes
    count = len(expected.end)
    dt = np.broadcast_to(np.float32(inputs['dt']), (count,))
    rows = np.arange(count)[:, None]
    side = expected.end
    start = np.where(inputs.get('release', False), inputs.get('release_arc', 0), inputs['arc_length'])
    gap = np.abs(start - np.broadcast_to(np.float32(inputs['interval']), (count, 2))[rows, side])
    drift = np.float32(inputs['relative_speed']) * dt[:, None]
    change = np.broadcast_to(np.float32(inputs['actual_change']), (count, 2))[rows, side]
    closing = -change + np.where(side, drift, -drift)
    eligible = (~np.asarray(inputs['held']) | inputs.get('release', False)) & (dt[:, None] > 0)
    near = eligible & ((np.abs(closing) < EPS) | (np.abs(closing - gap) < EPS * (1 + gap)))
    assert near.sum() <= 0.01 * near.size
    fixed = expected.held | (dt[:, None] == 0)
    scale = np.zeros_like(expected.support_reaction, dtype=np.float64)
    for impulse in (expected.received_impulse, expected.release_impulse, expected.holding_impulse):
        np.add.at(scale, (rows, side), np.abs(impulse.astype(float)))
    np.divide(scale, dt[:, None, None], out=scale, where=dt[:, None, None] > 0)
    worst = (0., '', 0)
    for name, got, ref in zip(BINDING.writes, actual, expected, strict=True):
        assert got.shape == ref.shape
        if ref.dtype != np.float32:
            assert got.dtype == (bool if ref.dtype == bool else np.int32)
            exact(got, ref, err_msg=name)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all()
        if name in ('position', 'velocity', 'arc_length'):
            exact(got[fixed].view(np.uint32), ref[fixed].view(np.uint32), err_msg=name)
        if name == 'interval':
            exact(got, ref)
        if name == 'received_impulse':
            exact(got[~expected.captured], 0)
        if name == 'release_impulse':
            exact(got[~np.broadcast_to(inputs.get('release', False), side.shape)], 0)
        if name == 'holding_impulse':
            exact(got[~expected.held], 0)
        if name == 'support_reaction':
            exact(got[scale == 0], 0)
        if name == 'cable_reaction':
            exact(got[expected.active_time == 0], 0)
        magnitude = scale if name == 'support_reaction' else np.abs(ref.astype(float))
        ratios = np.abs(got.astype(float) - ref) / (EPS * (1 + magnitude))
        index = np.unravel_index(ratios.argmax(), ratios.shape)
        assert ratios[index] <= 1, (name, index, got[index], ref[index], ratios[index])
        worst = max(worst, (float(ratios[index]), name, int(index[0])))


def scene(count, seed):
    rng = np.random.default_rng(seed)
    shape = (count, 5)

    def sample(size=(*shape, 3), low=-1., high=1.):
        return rng.uniform(low, high, size).astype(np.float32)

    end = np.bitwise_xor([0, 0, 1, 1, 0], rng.integers(2, size=(count, 1))).astype(np.int32)
    interval = np.stack((sample(count), sample(count, 11, 15)), axis=1)
    gap = sample(shape, 0.4, 1.5)
    gap[:, 3:] += 4
    arc = np.where(end, interval[:, 1:] - gap, interval[:, :1] + gap)
    return dict(mass_id=np.stack([rng.permutation([2**30 + 5, 7, 13, 0, 9]) for _ in range(count)]), end=end,
                held=False, arc_length=arc, position=sample(), velocity=sample(), interval=interval,
                mass=sample(shape, 1, 2), relative_speed=sample(shape, -0.2, 0.2),
                actual_change=sample((count, 2), -3, -2.5), endpoint_position=sample((count, 2, 3)),
                endpoint_velocity=sample((count, 2, 3)), cable_force=sample(), external_force=sample(),
                dt=sample(count, 0.5, 1.5))


@pytest.mark.parametrize('count,seed', [(1, 12), (7, 19), (129, 156), (7, 512)])
def test_both_ends(launch, count, seed):
    inputs = scene(count, seed)
    actual = launch(inputs)
    check(actual, numpy_ref.run(**inputs), inputs)
    exact(actual.captured[:, :3], True)
    exact(actual.captured[:, 3:], False)


@pytest.mark.parametrize('gap,change,slide,hit', [
    (1, -4, 0, True), (5, -4, 0, False), (1, 2, 0, False), (0, -2, 0, True),
    (2, 0, -2, True), (2, -4, 1.5, False), (2, 2, -3, True), (2, 1, 1, False),
])
def test_kernel_sweep(launch, gap, change, slide, hit):
    inputs = dict(mass_id=71, end=0, held=False, arc_length=np.array([[10 + gap]], np.float32),
                  position=[3, 0, 0], velocity=[1, 0, 0], interval=[10, 20], mass=2, relative_speed=slide,
                  actual_change=[change, 0], endpoint_position=[[9, 0, 0], [13, 0, 0]],
                  endpoint_velocity=[[-0.5, 0, 0], [3, 0, 0]], cable_force=[4, 0, 0], external_force=[2, 0, 0], dt=2)
    actual = launch(inputs)
    check(actual, numpy_ref.run(**inputs), inputs)
    exact(actual.captured, hit)
    exact(actual.support_reaction[:, 1], 0)


@pytest.mark.parametrize('stationary', [True, False])
def test_threshold(launch, stationary):
    inputs = scene(129, 91)
    inputs['relative_speed'] = 0
    inputs['interval'][0] = [0, 12]
    inputs['end'][0, 0] = 0
    inputs['arc_length'][0, 0] = 0 if stationary else 3
    inputs['actual_change'][0, 0] = 0 if stationary else -3
    inputs['arc_length'][0, 1:] = [1, 11, 8, 5]
    inputs['end'][0, 1:] = [0, 1, 1, 0]
    if stationary:
        inputs['relative_speed'] = np.zeros((129, 5), np.float32)
        inputs['relative_speed'][0, [1, 4]] = 0.25
    actual = launch(inputs)
    check(actual, numpy_ref.run(**inputs), inputs)
    exact(actual.captured[0, 0], not stationary)


def test_zero_step(launch):
    inputs = scene(7, 42)
    inputs.update(dt=0, held=[True, False, True, False, False], actual_change=0)
    actual = launch(inputs)
    check(actual, numpy_ref.run(**inputs), inputs)
    exact(actual.support_reaction, 0)
    exact(actual.velocity, inputs['velocity'])


def test_history(launch):
    inputs = scene(7, 78)
    inputs.update(interval=[0, 14], arc_length=np.tile(np.float32([1, 2, 13, 12, 6]), (7, 1)),
                  end=[0, 0, 1, 1, 0], relative_speed=0, actual_change=[-3, -3])
    device, reference = inputs.copy(), inputs.copy()
    for frame, change in enumerate(([-3, -3], [2, 2], [1, -2], [-4, 1])):
        for values in (device, reference):
            values.update(actual_change=change, endpoint_velocity=inputs['endpoint_velocity'] + frame * 0.25,
                          endpoint_position=inputs['endpoint_position'] - frame, release=False)
            if frame == 2:
                values.update(release=[True, False, True, False, False], release_arc=[2, 0, 12, 0, 0],
                              release_position=[4, -1, 2], release_velocity=[-1, 0, 2])
        actual = launch(device)
        expected = numpy_ref.run(**reference)
        check(actual, expected, reference)
        if frame == 1:
            exact(actual.captured, False)
            exact(actual.received_impulse, 0)
            exact(actual.cable_reaction[:, :4], 0)
        if frame == 2:
            exact(actual.held[:, 0], False)
            exact(actual.captured[:, 2], True)
        if frame == 3:
            exact(actual.captured[:, 0], True)
        for name in STATE:
            device[name] = getattr(actual, name)
            reference[name] = getattr(expected, name)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['double_force', 'reclaim'])
def test_nki_fault(monkeypatch, fault):
    from neuron_sim.cable.supports.cable_reel_handoff import kernel as reel
    from tests.support import kernel_contract_checks as _testing

    inputs = scene(7, 36)
    inputs.update(held=[True, False, False, False, False])
    expected = numpy_ref.run(**inputs)
    emit = reel.emit

    def corrupted(cx):
        emit(cx)
        if fault == 'double_force':
            total = cx.fields['support_reaction']
            cx.issue('add', total, total, total)
        else:
            cx.fields['captured'] = cx.fields['held']

    monkeypatch.setattr(reel, 'emit', corrupted)
    with _testing.simulator_only():
        actual = reel.run(**inputs)
    with pytest.raises(AssertionError, match='support_reaction|captured'):
        check(actual, expected, inputs)


@pytest.mark.simulator
@pytest.mark.parametrize('bad', [dict(mass_id=[1, 2, 3, 4, 1]), dict(end=2), dict(mass=0), dict(release=True),
                                 dict(held=True, release=True), dict(dt=0), dict(actual_change=[-10, -10]),
                                 dict(end=0, relative_speed=50), dict(cable_force=np.nan)])
def test_nki_invalid(bad):
    from neuron_sim.cable.supports.cable_reel_handoff import kernel as reel

    inputs = scene(1, 57)
    inputs.update(bad)
    with pytest.raises(ValueError):
        reel.run(**inputs)
