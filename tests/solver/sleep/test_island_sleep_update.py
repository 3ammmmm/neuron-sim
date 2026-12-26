"""Independent graph traversal and scalar sleep trajectories for the reference.

Then independent state feedback through the simulator and the reference, and every physical frame through
trn2 compilation and instruction simulation.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.flags import bit
from neuron_sim.solver.sleep.island_sleep_update.reference import run
from neuron_sim.solver.sleep.island_sleep_update.reference import run as reference


def _reference_frame(dtype, nenv=1, nbody=5, nedge=0):
    shape = (nenv, nbody)
    return dict(body_island=np.full(shape, -1, np.int32), dynamic=np.ones(shape, bool),
                velocity=np.zeros((*shape, 3), dtype), omega=np.zeros((*shape, 3), dtype),
                linear_threshold=dtype(1), angular_threshold=dtype(2), sleep_duration=dtype(.5),
                dt=dtype(.125), quiet_time=np.zeros(shape, dtype), asleep=np.zeros(shape, bool),
                wake=np.zeros(shape, bool), edges=np.full((nenv, nedge, 2), -1, np.int32),
                valid=np.zeros((nenv, nedge), bool), flags=np.zeros(nenv, np.int32))


def _advance(frame):
    result = run(**frame)
    assert result.quiet_time.dtype == frame['velocity'].dtype
    assert result.asleep.dtype == np.bool_
    assert result.flags.dtype == np.int32
    frame.update(result._asdict())
    return result


def _components(labels, dynamic, edges, valid):
    neighbors = {body: set() for body in np.flatnonzero(dynamic)}
    first = {}
    for body in neighbors:
        if labels[body] >= 0:
            root = first.setdefault(labels[body], body)
            neighbors[root].add(body)
            neighbors[body].add(root)
    for left, right in edges[valid]:
        if left in neighbors and right in neighbors:
            neighbors[left].add(right)
            neighbors[right].add(left)
    unseen = set(neighbors)
    while unseen:
        stack = [unseen.pop()]
        group = []
        while stack:
            body = stack.pop()
            group.append(body)
            for other in neighbors[body]:
                if other in unseen:
                    unseen.remove(other)
                    stack.append(other)
        yield group


def _reference(frame, timers, asleep):
    elapsed = np.zeros_like(timers)
    sleeping = np.zeros_like(asleep)
    for env, labels in enumerate(frame['body_island']):
        groups = _components(labels, frame['dynamic'][env], frame['edges'][env], frame['valid'][env])
        for group in groups:
            previous = {asleep[env, body] for body in group}
            if len(previous) > 1 or any(
                frame['wake'][env, body]
                or math.hypot(*frame['velocity'][env, body]) > frame['linear_threshold'][env]
                or math.hypot(*frame['omega'][env, body]) > frame['angular_threshold'][env]
                for body in group
            ):
                continue
            duration = frame['sleep_duration'][env]
            time = min(timers[env, body] for body in group) + frame['dt'][env]
            if True in previous or time >= duration:
                time = duration
                sleeping[env, group] = True
            elapsed[env, group] = time
    return elapsed, sleeping


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_trajectory(dtype, nenv):
    rng = np.random.default_rng(6006)
    frame = _reference_frame(dtype, nenv, 9, 6)
    shape = frame['dynamic'].shape
    frame['dynamic'][:] = rng.random(shape) > .2
    for name in ('linear_threshold', 'angular_threshold', 'sleep_duration'):
        frame[name] = rng.choice([.25, .5, .75], nenv).astype(dtype)
    timers = np.zeros(shape, dtype)
    asleep = np.zeros(shape, bool)
    for step in range(24):
        if step % 4 == 0:
            frame['body_island'][:] = rng.integers(-3, 5, shape).clip(min=-1)
            frame['edges'][:] = rng.integers(0, 9, frame['edges'].shape)
            frame['valid'][:] = rng.random((nenv, 6)) < .55
        frame['dt'] = rng.choice([.0625, .125, .25], nenv).astype(dtype)
        frame['wake'][:] = rng.random(shape) < .025
        for name in ('velocity', 'omega'):
            frame[name][:] = rng.normal(size=(*shape, 3)) * (rng.random(shape) < .025)[..., None]
        timers, asleep = _reference(frame, timers, asleep)
        result = _advance(frame)
        np.testing.assert_array_equal(result.quiet_time, timers)
        np.testing.assert_array_equal(result.asleep, asleep)
        np.testing.assert_array_equal(result.flags, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_clock_and_split(dtype):
    frame = _reference_frame(dtype, nbody=3)
    frame['body_island'][0] = [18, 18, -1]
    frame['quiet_time'][0] = [.375, .125, .375]
    for time in (.25, .375, .5, .5):
        result = _advance(frame)
        np.testing.assert_array_equal(result.quiet_time, [[time, time, .5]])
        np.testing.assert_array_equal(result.asleep, [[time == .5, time == .5, True]])
    frame['body_island'][0] = [-1, -1, -1]
    frame['wake'][0, 0] = True
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[0, .5, .5]])
    frame['wake'][:] = False
    frame['body_island'][0] = [5, 5, 7]
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[0, 0, .5]])
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[.125, .125, .5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_split_and_relabel_mid_countdown(dtype):
    frame = _reference_frame(dtype, nbody=4, nedge=2)
    frame['edges'][0] = [[0, 1], [2, 3]]
    frame['valid'][:] = True
    frame['quiet_time'][0] = [.125, .25, 0, .125]
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[.25, .25, .125, .125]])
    frame['valid'][:] = False
    frame['body_island'][0] = [8, 9, 9, 8]
    frame['dt'] = dtype(.25)
    frame['wake'][0, 1] = True
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[.375, 0, 0, .375]])
    frame['body_island'][0] = [9, 8, 8, 9]
    frame['wake'][:] = False
    frame['dt'] = dtype(.0625)
    assert not _advance(frame).asleep.any()
    result = _advance(frame)
    np.testing.assert_array_equal(result.quiet_time, [[.5, .125, .125, .5]])
    np.testing.assert_array_equal(result.asleep, [[True, False, False, True]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('source', ['wake', 'velocity', 'omega'])
def test_transitive_wake(dtype, source):
    frame = _reference_frame(dtype, nbody=8, nedge=6)
    frame['body_island'][0] = [7, 7, 13, 13, -1, -1, -1, -1]
    frame['edges'][0] = [[5, 4], [3, 4], [2, 1], [5, 6], [2, 1], [6, 7]]
    frame['valid'][0, :-1] = True
    frame['asleep'][:] = True
    frame['quiet_time'][:] = .5
    frame[source][0, 0] = True if source == 'wake' else [0, -3, 0]
    result = _advance(frame)
    np.testing.assert_array_equal(result.asleep, [[False] * 7 + [True]])
    np.testing.assert_array_equal(result.quiet_time, [[0] * 7 + [.5]])
    frame[source][:] = 0
    frame['valid'][0, 1] = False
    frame['wake'][0, 2] = True
    np.testing.assert_array_equal(_advance(frame).quiet_time, [[0, 0, 0, 0, .125, .125, .125, .5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'limit'), [('velocity', 1), ('omega', 2)])
def test_speed_boundary(dtype, field, limit):
    frame = _reference_frame(dtype)
    frame['quiet_time'][:] = .375
    frame[field][0, :3, 2] = [np.nextafter(dtype(limit), dtype(0)), -limit, np.nextafter(dtype(limit), dtype(3))]
    frame[field][0, 3, :2] = .75 * limit
    result = _advance(frame)
    np.testing.assert_array_equal(result.asleep, [[True, True, False, False, True]])
    np.testing.assert_array_equal(result.quiet_time, [[.5, .5, 0, 0, .5]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_body_and_padding(dtype):
    frame = _reference_frame(dtype, nedge=4)
    frame['dynamic'][0, 2] = False
    frame['body_island'][0] = [1, 1, 2, 2, 2]
    frame['edges'][0] = [[1, 2], [2, 3], [-1, 99], [1, 4]]
    frame['valid'][0, :2] = True
    frame['wake'][0, [0, 2]] = True
    frame['velocity'][0, 2] = np.nan
    frame['quiet_time'][:] = .375
    frame['quiet_time'][0, 2] = np.inf
    result = _advance(frame)
    np.testing.assert_array_equal(result.quiet_time, [[0, 0, 0, .5, .5]])
    np.testing.assert_array_equal(result.asleep, [[False, False, False, True, True]])
    np.testing.assert_array_equal(result.flags, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'value'), [('velocity', np.nan), ('omega', -np.inf), ('velocity', 2e10),
                                              ('quiet_time', -.5), ('quiet_time', np.nan), ('body_island', -2)])
def test_bad_member_is_local(dtype, field, value):
    frame = _reference_frame(dtype, 3, 3, 1)
    frame['edges'][:] = [0, 1]
    frame['valid'][:] = True
    frame['flags'][:] = [4, 8, 16]
    frame['quiet_time'][:] = .375
    frame[field][1, 0] = value
    before = {key: array.copy() for key, array in frame.items()}
    result = run(**frame)
    np.testing.assert_array_equal(result.flags, [4, 8 | (1 << bit('BAD_STATE')), 16])
    np.testing.assert_array_equal(result.quiet_time, [[.5] * 3, [0, 0, .5], [.5] * 3])
    np.testing.assert_array_equal(result.asleep, result.quiet_time == .5)
    for key in before:
        np.testing.assert_array_equal(frame[key], before[key])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['dt', 'linear_threshold', 'angular_threshold', 'sleep_duration', 'edges'])
def test_bad_environment(dtype, field):
    frame = _reference_frame(dtype, 2, 2, 1)
    frame['quiet_time'][:] = .375
    if field == 'edges':
        frame['valid'][1] = True
        frame['edges'][1] = [0, 2]
    else:
        frame[field] = np.array([frame[field], 0 if field == 'dt' else -1], dtype)
    result = _advance(frame)
    np.testing.assert_array_equal(result.flags, [0, 1 << bit('BAD_STATE')])
    np.testing.assert_array_equal(result.quiet_time, [[.5, .5], [0, 0]])
    np.testing.assert_array_equal(result.asleep, [[True, True], [False, False]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('nenv', 'nbody'), [(0, 4), (3, 0), (1, 4)])
def test_empty(dtype, nenv, nbody):
    frame = _reference_frame(dtype, nenv, nbody, 2)
    frame['dynamic'][:] = False
    del frame['flags']
    result = _advance(frame)
    assert result.quiet_time.shape == result.asleep.shape == (nenv, nbody)
    assert result.flags.shape == (nenv,)
    assert not any(array.any() for array in result)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_duration_and_sleep_latch(dtype):
    frame = _reference_frame(dtype, 2, 2)
    frame['sleep_duration'] = np.array([0, 1], dtype)
    frame['wake'][0, 1] = True
    frame['asleep'][1, 0] = True
    result = _advance(frame)
    np.testing.assert_array_equal(result.asleep, [[True, False], [True, False]])
    np.testing.assert_array_equal(result.quiet_time, [[0, 0], [1, .125]])


CASES = [(scenario, nenv) for scenario in ('chain', 'mixed') for nenv in (1, 7, 129)] + [('faults', 17)]


def _frame(nenv, bodies=8, slots=5):
    shape = (nenv, bodies)
    return dict(body_island=np.full(shape, -1, np.int32), dynamic=np.ones(shape, bool),
                velocity=np.zeros((*shape, 3), np.float32), omega=np.zeros((*shape, 3), np.float32),
                linear_threshold=np.ones(nenv, np.float32), angular_threshold=np.full(nenv, 2, np.float32),
                sleep_duration=np.full(nenv, .5, np.float32), dt=np.full(nenv, .125, np.float32),
                quiet_time=np.zeros(shape, np.float32), asleep=np.zeros(shape, bool), wake=np.zeros(shape, bool),
                edges=np.full((nenv, slots, 2), -1, np.int32), valid=np.zeros((nenv, slots), bool),
                flags=np.arange(nenv, dtype=np.int32) * 2 | 0x40000000)


def _chain(frame, step):
    frame['edges'][:] = [[6, 5], [4, 5], [3, 4], [2, 3], [1, 2]]
    frame['valid'][:] = step < 3
    frame['body_island'][:, :2] = 77
    frame['wake'][:] = False
    if step == 0:
        frame['quiet_time'][:] = .375
        frame['quiet_time'][:-1, 5] = .125
    elif step == 1:
        frame['wake'][-1, 0] = True
    elif step == 2:
        frame['dynamic'][:, 3] = False
        frame['wake'][:, 1] = True
        frame['velocity'][:, 3] = np.nan
    elif step == 3:
        frame['body_island'][:] = [2, 1, 2, 2, 1, 2, 7, 7]
        frame['dt'][:] = .25
    else:
        frame['body_island'][:] = [2**25, 2**25 + 1, -1, -1, 1, 2, 3, 4]
        frame['wake'][:, 0] = True
        frame['sleep_duration'][-1] = 0


def _mixed(frame, step, rng):
    shape = frame['asleep'].shape
    frame['dynamic'][:] = rng.random(shape) > .15
    frame['body_island'][:] = rng.integers(-2, 5, shape).clip(min=-1)
    frame['edges'][:] = rng.integers(0, shape[1], frame['edges'].shape)
    frame['valid'][:] = rng.random(frame['valid'].shape) < .35
    frame['wake'][:] = rng.random(shape) < .04
    frame['dt'][:] = rng.uniform(.01, .3, shape[0])
    frame['sleep_duration'][:] = rng.uniform(.2, .7, shape[0])
    for name in ('velocity', 'omega'):
        frame[name][:] = rng.normal(size=(*shape, 3)) * (rng.random(shape) < .05)[..., None]
    frame['dynamic'][-1] = True
    frame['valid'][-1] = False
    frame['body_island'][-1] = -1
    frame['wake'][-1] = False
    for name, limit in (('velocity', np.float32(1)), ('omega', np.float32(2))):
        frame[name][-1] = 0
        offset = 0 if name == 'velocity' else 4
        frame[name][-1, offset:offset + 3, 1] = [np.nextafter(limit, np.float32(0)), -limit,
                                                 np.nextafter(limit, np.float32(3))]
        frame[name][-1, offset + 3, :2] = .75 * limit
    if step == 1:
        frame['velocity'][-1, 0] = np.nan
        frame['omega'][-1, 1] = -np.inf
        frame['body_island'][-1, 4:6] = -2
    if step == 2:
        frame['valid'][-1, 0] = True
        frame['edges'][-1, 0] = [0, 8]
    if step == 3:
        frame['dt'][-1] = 0
        if shape[0] > 1:
            frame['angular_threshold'][0] = np.nan
    if step == 4:
        frame['angular_threshold'][:] = 2
        frame['sleep_duration'][-1] = 0


def _faults(frame, step):
    if step == 0:
        frame['quiet_time'][:] = .375
        frame['quiet_time'][0, 0] = np.nan
        frame['quiet_time'][1, 0] = np.inf
        frame['quiet_time'][2, 0] = -.1
        frame['velocity'][3, 0] = np.nan
        frame['omega'][4, 0] = np.inf
        frame['velocity'][5, 0] = 2e10
        frame['body_island'][6, 0] = -2
        frame['edges'][:, 0] = [0, 1]
        frame['valid'][:, 0] = True
        frame['edges'][7:9, 0] = [[-1, 0], [7, 8]]
        frame['dt'][9] = 0
        frame['linear_threshold'][10] = -1
        frame['angular_threshold'][11] = np.nan
        frame['sleep_duration'][12] = np.inf
        frame['dynamic'][13, 0] = False
        frame['velocity'][13, 0] = np.nan
        frame['linear_threshold'][14] = 1e-30
        frame['velocity'][14, 1, 0] = 2e-30
        frame['body_island'][15] = [1, 1, 1, 1, -1, -1, -1, -1]
        frame['asleep'][15, 0] = True
    elif step == 1:
        frame['velocity'][:] = 0
        frame['omega'][:] = 0
        frame['body_island'][:] = -1
        frame['valid'][:] = False
        frame['dt'][:] = .125
        frame['linear_threshold'][:] = 1
        frame['angular_threshold'][:] = 2
        frame['sleep_duration'][:] = 1
    else:
        _chain(frame, 1)
        frame['wake'][:] = False
        frame['velocity'][:, 0, 1] = 2 if step == 3 else 0
        frame['omega'][:, 6, 0] = 3 if step == 4 else 0


def _trajectory(scenario, nenv, launch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.sleep.island_sleep_update import kernel as sleep

    rng = np.random.default_rng(106)
    frame = _frame(nenv)
    kernel = sleep.build(8, 5)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    previous = {}
    results = []
    for step in range(5):
        if scenario == 'chain':
            _chain(frame, step)
        elif scenario == 'faults':
            _faults(frame, step)
        else:
            _mixed(frame, step, rng)
        expected = reference(**frame)
        inputs = sleep.bind(**(frame | previous))
        chunks = [launch(kernel, args, step, batch) for batch, args in enumerate(kernel.batches(inputs))]
        assert len(chunks) == (nenv + 127) // 128
        timers, bits, flags = [np.concatenate(parts)[:nenv, 0, :, 0] for parts in zip(*chunks, strict=True)]
        results.append((timers, bits, flags[:, 0], expected, frame['dynamic'].copy()))
        previous = dict(quiet_time=timers, asleep=bits.astype(bool), flags=flags[:, 0])
        frame.update(expected._asdict())
    return results


def _check(result, step):
    timers, bits, flags, expected, dynamic = result
    np.testing.assert_array_equal(bits, expected.asleep.astype(np.int32), strict=True)
    np.testing.assert_array_equal(flags, expected.flags, strict=True)
    target = expected.quiet_time
    assert timers.dtype == target.dtype == np.float32
    exact = ~dynamic | (target == 0) | ~np.isfinite(target)
    np.testing.assert_array_equal(timers[exact], target[exact], strict=True)
    np.testing.assert_array_equal(np.isfinite(timers), np.isfinite(target))
    finite = np.isfinite(target)
    difference = np.zeros(target.shape, np.float64)
    difference[finite] = np.abs(timers[finite].astype(np.float64) - target[finite])
    ratio = difference / (1 + np.abs(np.where(finite, target, 0).astype(np.float64)))
    env, body = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'nenv={len(target)} step={step} ratio={ratio.max():.10g} env={env} body={body} exempt=0'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


@pytest.fixture(scope='module', params=CASES)
def simulated(request):
    return _trajectory(*request.param, lambda kernel, args, step, batch: kernel.simulate_batch(*args))


@pytest.mark.simulator
@pytest.mark.parametrize('step', range(5))
def test_simulated_frames(simulated, step):
    _check(simulated[step], step)


@pytest.mark.simulator
def test_wake_over_chain():
    from neuron_sim.solver.sleep.island_sleep_update import kernel as sleep

    frame = _frame(1)
    _chain(frame, 0)
    asleep = sleep.run(**frame)
    assert asleep.asleep.all()
    frame.update(asleep._asdict())
    _chain(frame, 1)
    awake = sleep.run(**frame)
    np.testing.assert_array_equal(awake.quiet_time, [[0] * 7 + [.5]])
    np.testing.assert_array_equal(awake.asleep, [[False] * 7 + [True]])


@pytest.mark.simulator
@pytest.mark.parametrize(('field', 'bad'), [('velocity', np.inf), ('omega', np.nan), ('velocity', 2e10),
                                            ('quiet_time', np.nan), ('quiet_time', -.1), ('body_island', -2)])
def test_component_fault(field, bad):
    from neuron_sim.solver.sleep.island_sleep_update import kernel as sleep

    frame = _frame(3, 4, 0)
    frame['body_island'][:] = [1, 1, 2, 2]
    frame['dynamic'][:, 3] = False
    frame[field][0, 0] = bad
    frame[field][1, 3] = bad
    result = sleep.run(**frame, G=2)
    for value, target in zip(result, reference(**frame), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
    assert result.flags[0] == frame['flags'][0] | (1 << bit('BAD_STATE'))


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'bodies'), [(0, 2), (3, 0), (1, 1)])
def test_empty_and_singleton(nenv, bodies):
    from neuron_sim.solver.sleep.island_sleep_update import kernel as sleep

    frame = _frame(nenv, bodies, 0)
    del frame['flags']
    frame['dt'] = .25
    for value, target in zip(sleep.run(**frame), reference(**frame), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)


@pytest.fixture(scope='module', params=CASES)
def compiled(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp('sleep')
    from tests.support import compiled

    def launch(kernel, args, step, batch):
        artifacts = folder / f'{step}-{batch}'
        artifacts.mkdir()
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        assert (artifacts / 'sg00' / 'instruction_stats.txt').stat().st_size > 0
        return outputs

    return _trajectory(*request.param, launch)


@pytest.mark.compiled
@pytest.mark.parametrize('step', range(5))
def test_compiled_frames(compiled, step):
    _check(compiled[step], step)
