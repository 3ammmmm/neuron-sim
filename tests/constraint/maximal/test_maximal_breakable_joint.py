"""Load histories, dense block solves and two-ended impulse replay.

Dynamic breakable-joint histories, independently advanced on either NKI execution level.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_breakable_joint import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_breakable_joint.reference import initial_state, run
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, pairs=((0, 1),)):
    bodies = max((max(pair) for pair in pairs), default=1) + 1
    joints = len(pairs)

    def tile(value, *shape):
        return np.broadcast_to(value, (count, *shape, *np.shape(value))).astype(dtype)

    unit = [1, 0, 0, 0]
    return dict(xpos=tile(0, bodies, 3), xquat=tile(unit, bodies), velocity=tile(0, bodies, 3),
                omega=tile(0, bodies, 3), mass=tile(1, bodies), inertia=tile(np.eye(3), bodies),
                force=tile(0, bodies, 3), torque=tile(0, bodies, 3), gravity=0, dt=tile(.125),
                body_id=np.array(pairs, int).reshape(-1, 2), local_pos=tile(0, joints, 2, 3),
                local_quat=tile(unit, joints, 2), ref_pos=tile(0, joints, 3), ref_quat=tile(unit, joints),
                limits=tile([4, 6], joints), hold=tile([.23, .18], joints), valid=tile(1, joints).astype(bool))


def _advance(data, out):
    for name in ('xpos', 'xquat', 'velocity', 'omega', 'state'):
        data[name] = getattr(out, name)


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    reference = np.broadcast_to(np.asarray(expected, float), actual.shape)
    ratio = np.abs(actual.astype(float) - reference) / ((1 + np.abs(reference)) * 16 * np.finfo(dtype).eps)
    peak = ratio.max(initial=0)
    assert peak <= 1, (actual, reference)


@pytest.mark.parametrize('history', [
    [(12, 0, 2), (0, 0, 2), (9, 0, 2)],
    [(8, 0, 2), (-9, 0, 2), (0, 0, 2)],
    [(0, 8, 1), (0, -10, 2), (0, 12, 3)],
    [(7, 0, 2), (0, 9, 2), (8, 0, 2), (0, -8, 2)],
    [(7, 8, 1), (10, 9, 3), (15, 0, 2)],
    [(7, 0, 1), (8, 0, 1), (9, 0, 1), (10, 0, 2)],
    [(9, 8, 2), (1, 9, 1), (9, 0, 2)],
    [(7, 0, 2), (7, 0, 0), (7, 0, 2), (7, 0, 2)],
])
def test_history(dtype, history):
    data = _case(dtype)
    data['mass'][0, 0] = 0
    first, when, elapsed = -1, -1, 0
    recorded, cause = [0, 0], [False, False]
    since = [None, None]
    for step, (push, twist, ticks) in enumerate(history):
        dt = (ticks or 1) / 16
        data['valid'][:] = bool(ticks)
        data['dt'][:] = dt
        data['force'][0, 1, 0] = push
        data['torque'][0, 1, 0] = twist
        out = run(**data)
        active = first < 0 and bool(ticks)
        linear = data['velocity'][0, 1, 0].item() + dt * push
        spin = data['omega'][0, 1, 0].item() + dt * twist
        load = [abs(linear) / dt, abs(spin) / dt] if active else [0, 0]
        over = [load[0] > 4, load[1] > 6]
        for channel, high in enumerate(over):
            if not high:
                since[channel] = None
            elif since[channel] is None:
                since[channel] = elapsed
        elapsed += dt
        duration = [0 if start is None else elapsed - start for start in since]
        mature = [duration[0] >= .23, duration[1] >= .18]
        if any(mature):
            first, when, recorded, cause = step, elapsed, load, mature
        np.testing.assert_array_equal(out.active, active)
        np.testing.assert_array_equal(out.over[0, 0], over)
        np.testing.assert_array_equal(out.just_broken, first == step)
        np.testing.assert_array_equal(out.state.first_step, first)
        np.testing.assert_array_equal(out.state.cause[0, 0], cause)
        _check(out.load, load, dtype)
        _check(out.state.first_load, recorded, dtype)
        _check(out.state.first_time, when, dtype)
        _check(out.state.duration, duration, dtype)
        expected = [-linear, 0, 0, -spin, 0, 0] if active else [0] * 6
        _check(out.impulse, expected, dtype)
        np.testing.assert_array_equal(out.state.warm[0, 0], expected if first < 0 else [0] * 6)
        _check(out.velocity[0, 1], [0 if active else linear, 0, 0], dtype)
        _check(out.omega[0, 1], [0 if active else spin, 0, 0], dtype)
        _advance(data, out)


@pytest.mark.parametrize('iterations', [1, 3])
@pytest.mark.parametrize('warm', [False, True])
def test_shared_replay(dtype, iterations, warm):
    data = _case(dtype, pairs=((0, 1), (1, 2), (2, 0)))
    data['mass'][:] = [1, 2, 1]
    data['velocity'][0] = [[1, -.25, 0], [0, .5, -.5], [-.25, .5, 0]]
    data['omega'][0] = [[0, 0, .5], [.25, 0, -.25], [0, .5, 0]]
    data['local_pos'][0, :, 1, 0] = [.25, -.25, .125]
    data['ref_pos'][0, :, 1] = [-.25, .125, .25]
    data['limits'][:] = 100
    data['limits'][0, 0] = .01
    data['hold'][:] = .05
    state = initial_state(1, 3, dtype)
    if warm:
        state.warm[0] = np.arange(18).reshape(3, 6) / 64
    before = state.warm.copy()
    out = run(**data, state=state, iterations=iterations)
    np.testing.assert_array_equal(state.warm, before)
    inverse = np.diag(np.repeat([1, 1, .5, 1, 1, 1], 3))
    start = np.hstack((data['velocity'][0], data['omega'][0])).astype(float).ravel()
    jac = np.zeros((18, 18))
    for joint, ends in enumerate(data['body_id']):
        for side, body in enumerate(ends):
            arm = data['local_pos'][0, joint, side].astype(float)
            if not side:
                arm += data['ref_pos'][0, joint]
            block = np.eye(6)
            block[:3, 3:] = np.cross(np.eye(3), arm).T
            jac[6*joint:6*joint+6, 6*body:6*body+6] = block * (2 * side - 1)
    matrix = jac @ inverse @ jac.T
    rhs = -jac @ start
    net = before.astype(float).ravel()
    for _ in range(iterations):
        for offset in range(0, 18, 6):
            rows = slice(offset, offset + 6)
            net[rows] += np.linalg.solve(matrix[rows, rows], rhs[rows] - matrix[rows] @ net)
    _check(out.impulse[0], net.reshape(3, 6), dtype)
    _check(out.load[0], np.linalg.norm(net.reshape(3, 2, 3), axis=2) * 8, dtype)
    replay = (start + inverse @ jac.T @ net).reshape(3, 6)
    _check(out.velocity[0], replay[:, :3], dtype)
    _check(out.omega[0], replay[:, 3:], dtype)
    _check(out.xpos[0], replay[:, :3] / 8, dtype)
    np.testing.assert_array_equal(out.just_broken[0], [True, False, False])
    np.testing.assert_array_equal(out.state.warm[:, 0], 0)
    np.testing.assert_array_equal(out.state.warm[:, 1:], out.impulse[:, 1:])


def test_release_and_surviving_edge(dtype):
    data = _case(dtype, pairs=((0, 1), (1, 2)))
    data['hold'][:] = .1
    data['limits'][0, 1] = 100
    data['velocity'][0, 0, 0] = 4
    data['omega'][0, 0, 2] = 2
    out = run(**data)
    np.testing.assert_array_equal(out.just_broken[0], [True, False])
    _check(out.velocity[0, :, 0], [2, 1, 1], dtype)
    _check(out.omega[0, :, 2], [1, .5, .5], dtype)
    _advance(data, out)
    data['state'].warm[:, 0] = 37
    data['force'][0, :, 0] = [8, -8, 0]
    data['torque'][0, :, 2] = [4, 0, -4]
    for step in range(1, 4):
        out = run(**data)
        np.testing.assert_array_equal(out.active[0], [False, True])
        np.testing.assert_array_equal(out.impulse[:, 0], 0)
        np.testing.assert_array_equal(out.state.warm[:, 0], 0)
        np.testing.assert_array_equal(out.state.first_step[0], [0, -1])
        _check(out.impulse[0, 1], [-.5, 0, 0, 0, 0, .25], dtype)
        _check(out.velocity[0, :, 0], [2 + step, 1 - .5 * step, 1 - .5 * step], dtype)
        _check(out.omega[0, :, 2], [1 + .5 * step, .5 - .25 * step, .5 - .25 * step], dtype)
        distance = (step + 1) * (2 + .5 * step) / 8
        _check(out.xpos[0, 0], [distance, 0, 0], dtype)
        _check(out.xquat[0, 0], [math.cos(distance / 4), 0, 0, math.sin(distance / 4)], dtype)
        _advance(data, out)


def test_tail_and_threshold(dtype):
    data = _case(dtype, 129)
    data['mass'][:, 0] = 0
    data['dt'][::2] = .25
    data['force'][:, 1, :2] = [3, 4]
    data['force'][0, 1, :2] = [0, 4]
    data['force'][-1, 1] = 0
    data['torque'][-1, 1] = [0, 5, 5]
    data['valid'][7] = False
    data['hold'][2, 0, 0] = .25
    out = run(**data)
    expected = np.arange(129) % 2 == 0
    expected[0] = False
    np.testing.assert_array_equal(out.just_broken[:, 0], expected)
    np.testing.assert_array_equal(out.state.cause[-1, 0], [False, True])
    np.testing.assert_array_equal(out.over[0], False)
    np.testing.assert_array_equal(out.impulse[7], 0)
    _check(out.load[-1], [0, math.sqrt(50)], dtype)
    _check(out.state.first_time[:, 0], np.where(expected, .25, -1), dtype)


def test_rotated_warm_cancellation(dtype):
    data = _case(dtype)
    data['xquat'][0] = [[0, 0, 0, 1], [0, 0, 1, 0]]
    data['local_quat'][0, 0, 0] = [0, 1, 0, 0]
    data['local_pos'][0, 0] = [[.25, 0, 0], [.25, 0, .25]]
    data['ref_pos'][0, 0] = [0, 0, .25]
    data['dt'][:] = .5
    data['hold'][:] = 0
    data['limits'][:] = .1
    state = initial_state(1, 1, dtype)
    state.warm[:] = [.25, -.5, .25, .5, -.25, .5]
    out = run(**data, state=state, beta=.25)
    for field in (out.impulse, out.load, out.velocity, out.omega, out.state.warm):
        _check(field, 0, dtype)
    np.testing.assert_array_equal(out.just_broken, False)


def test_immediate_bias_failure(dtype):
    data = _case(dtype)
    data['xpos'][0, 1, 1] = 1
    data['hold'][:] = 0
    out = run(**data, beta=.25)
    _check(out.impulse, [0, -1, 0, 0, 0, 0], dtype)
    _check(out.load, [8, 0], dtype)
    _check(out.xpos[0, :, 1], [.125, .875], dtype)
    np.testing.assert_array_equal(out.state.cause[0, 0], [True, False])
    np.testing.assert_array_equal(out.just_broken, True)
    np.testing.assert_array_equal(out.state.warm, 0)


@pytest.mark.parametrize('pairs', [(), ((0, 1),)])
def test_reference_no_response(dtype, pairs):
    data = _case(dtype, 7, pairs)
    data['fixed'] = [True, False]
    data['kinematic'] = [False, True]
    data['velocity'][:, 1] = 3
    data['omega'][:, 0] = -2
    state = initial_state(7, len(pairs), dtype)
    state.warm[:] = 17
    state.duration[:] = 1
    out = run(**data, state=state)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(out, name), data[name])
    for field in (out.impulse, out.load, out.active, out.just_broken, out.state.warm, out.state.duration):
        np.testing.assert_array_equal(field, 0)


EPS = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['nki', 'compiler'])
def launch(request, tmp_path):
    if request.param == 'nki':
        return None
    helper = compiled_support.fresh()

    def compiled(kernel, *args):
        from nki import _config

        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            path, outputs = helper.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        stats = resources(folder)
        assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
        return outputs

    return compiled


def _compare(actual, reference, data):
    peak = 0.
    for got, want in ((actual, reference), (actual.state, reference.state)):
        for name in want._fields:
            if name == 'state':
                continue
            left, right = np.asarray(getattr(got, name)), np.asarray(getattr(want, name))
            assert left.shape == right.shape and left.dtype == right.dtype, name
            if right.dtype != np.float32:
                np.testing.assert_array_equal(left, right, err_msg=name)
                continue
            expected = right.astype(float)
            ratio = np.abs(left.astype(float) - expected) / (EPS * (1 + np.abs(expected)))
            maximum = ratio.max(initial=0.)
            assert maximum <= 1, (name, maximum, left, right)
            peak = max(peak, maximum)
    np.testing.assert_array_equal(actual.state.broken, reference.state.broken)
    disabled = ~reference.active
    np.testing.assert_array_equal(actual.impulse[disabled], 0)
    np.testing.assert_array_equal(actual.state.warm[actual.state.broken], 0)
    locked = (data['mass'] == 0) | data.get('fixed', False) | data.get('kinematic', False)
    for field in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(actual, field)[locked], data[field][locked])
    for value, threshold, eligible in ((reference.load, data['limits'], reference.active[..., None]),
                                       (reference.state.duration, data['hold'], reference.over)):
        near = eligible & (np.abs(value - threshold) < EPS * (np.abs(threshold) + 1))
        assert near.sum() <= .01 * near.size


def _history(data, launch, steps=1, change=None, group=1):
    from neuron_sim.constraint.maximal.maximal_breakable_joint import kernel as device

    expected = data.copy()
    for index in range(steps):
        if change:
            for inputs in (data, expected):
                change(inputs, index)
        reference = numpy_ref.run(**expected)
        actual = device.run(**data, launch=launch, G=group)
        _compare(actual, reference, data)
        _advance(data, actual)
        _advance(expected, reference)
        yield actual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('history,first,cause', [
    ([(9, 0, 2), (0, 0, 2), (8, 0, 2), (-8, 0, 2)], 3, [True, False]),
    ([(0, 9, 1), (0, -10, 2), (0, 12, 3)], 1, [False, True]),
    ([(8, 9, 1), (-7, 8, 3), (1, 0, 2)], 1, [True, True]),
    ([(7, 0, 2), (0, 0, 0), (8, 0, 2)], -1, [False, False]),
])
def test_clocks(launch, history, first, cause):
    data = _case(np.float32)
    data['mass'][:, 0] = 0

    def change(inputs, index):
        push, twist, ticks = history[index]
        inputs['dt'][:] = (ticks or 1) / 16
        inputs['valid'][:] = bool(ticks)
        inputs['force'][:, 1, 0] = push
        inputs['torque'][:, 1, 2] = twist

    results = list(_history(data, launch, len(history), change))
    np.testing.assert_array_equal(results[-1].state.first_step, first)
    np.testing.assert_array_equal(results[-1].state.cause[0, 0], cause)
    if first >= 0:
        np.testing.assert_array_equal(results[first].just_broken, True)
        np.testing.assert_array_equal(results[first].active, True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_release(launch):
    data = _case(np.float32, 7, ((0, 1), (1, 2)))
    data['hold'][:] = .1
    data['limits'][:, 1] = 100
    data['velocity'][:, 0, 0] = 4
    data['omega'][:, 0, 2] = 2

    def change(inputs, index):
        if index:
            inputs['state'].warm[:, 0] = 37
            inputs['force'][:, :, 0] = [8, -8, 0]
            inputs['torque'][:, :, 2] = [4, 0, -4]

    start, released, later = _history(data, launch, 3, change)
    np.testing.assert_array_equal(start.just_broken[0], [True, False])
    for index, result in enumerate((released, later), 1):
        np.testing.assert_array_equal(result.active[0], [False, True])
        assert abs(result.velocity[0, 0, 0] - (2 + index)) <= EPS * (3 + index)
        assert abs(result.impulse[0, 1, 0] + .5) <= EPS * 1.5


@pytest.mark.simulator
@pytest.mark.compiled
def test_tail(launch):
    data = _case(np.float32, 129)
    data['mass'][:, 0] = 0
    data['dt'][::2] = .25
    data['force'][:, 1, :2] = [3, 4]
    data['force'][0, 1, :2] = [0, 4]
    data['force'][-1, 1] = 0
    data['torque'][-1, 1] = [0, 5, 5]
    data['valid'][7] = False
    data['hold'][2, 0, 0] = .25
    result, = _history(data, launch)
    np.testing.assert_array_equal(result.state.cause[-1, 0], [False, True])
    np.testing.assert_array_equal(result.over[0], False)


@pytest.mark.simulator
@pytest.mark.compiled
def test_changing_frames(launch):
    data = _case(np.float32, 7, ((0, 1), (1, 2)))
    data['iterations'] = 2
    data['mass'][:] = [1, 2, 1]
    data['inertia'][:, 1] = [[2, .125, 0], [.125, 1, 0], [0, 0, 1.5]]
    data['state'] = numpy_ref.initial_state(7, 2, np.float32)
    data['state'].warm[:] = np.arange(12).reshape(2, 6) / 64
    data['velocity'][:, 0] = [1, -.25, .25]
    data['omega'][:, 1] = [.25, 0, -.25]
    data['limits'][:] = 100
    data['beta'] = .0625
    data['gravity'] = [0, 0, -1]
    data['local_pos'][:, :, 1, 0] = [.25, -.25]

    def change(inputs, index):
        inputs['ref_pos'][:, :, 1] = [-.25, .125] if not index else [.125, -.25]
        inputs['local_quat'][:, 0, 0] = [0, -1, 0, 0] if not index else [.8, 0, .6, 0]
        inputs['ref_quat'][:, 1] = [2, 0, 0, 0] if not index else [1, 0, 0, 1]

    before, after = _history(data, launch, 2, change, group=2)
    assert not np.array_equal(before.impulse, after.impulse)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_no_response(launch):
    data = _case(np.float32, 7)
    data['fixed'], data['kinematic'] = [True, False], [False, True]
    data['velocity'][:, 1] = 3
    data['omega'][:, 0] = -2
    data['state'] = numpy_ref.initial_state(7, 1, np.float32)
    data['state'].warm[:] = 17
    data['state'].duration[:] = 1
    result, = _history(data, launch)
    np.testing.assert_array_equal(result.active, False)
    np.testing.assert_array_equal(result.state.duration, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_immediate_bias(launch):
    data = _case(np.float32)
    data['xpos'][0, 1, 1] = 1
    data['hold'][:] = 0
    data['beta'] = .25
    data['state'] = numpy_ref.initial_state(1, 1, np.float32)._replace(step=2**24 + 1)
    result, = _history(data, launch)
    np.testing.assert_array_equal(result.just_broken, True)
    assert abs(result.impulse[0, 0, 1] + 1) <= 2 * EPS


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_topology(launch):
    data = _case(np.float32, 7, ())
    data['gravity'] = [0, 0, -2]
    data['omega'][:, 0, 1] = .5
    data['force'][:, 1, 0] = 8
    result, = _history(data, launch)
    assert np.all(np.abs(result.velocity[:, 1, 0] - 1) <= 2 * EPS)
    assert result.state.warm.shape == (7, 0, 6)
