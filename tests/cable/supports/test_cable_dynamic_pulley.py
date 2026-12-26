"""Independent endpoint and rotor balances for two unilateral spans.

The kernel cases replay the same pulley build against the reference through both NKI execution paths.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_dynamic_pulley.reference import run
from neuron_sim.cable.supports.cable_dynamic_pulley.reference import run as reference

EPS = 16 * np.finfo(np.float32).eps
STATE = ('position', 'velocity', 'center', 'length', 'angle', 'angular_velocity')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def endpoints(dtype, left, right):
    return np.array([[[left, 0, 0], [0, right, 0]]], dtype=dtype)


@pytest.mark.parametrize(('sides', 'speed', 'drive', 'exchange', 'loads'), [
    ((3, 3), 0, 0, 0, (1, 1)),
    ((4, 2.5), 0, 0, 0.5, (1.5, 1)),
    ((2.5, 4), 0, 0, -0.5, (1, 1.5)),
    ((3, 1), 0, 0, 0.5, (0.5, 0)),
    ((0, 3), 0, 0, -0.5, (0, 0.5)),
    ((1, 1), 0.5, -1, -0.5, (0, 0)),
    ((2, 2), 0, 1, 0.5, (0, 0.5)),
    ((2.25, 1), 0, 0.5, 0.5, (0, 0)),
])
def test_reference_balance(dtype, sides, speed, drive, exchange, loads):
    position = endpoints(dtype, *sides)
    result = run(position, np.zeros_like(position), 1, 0, 0, 2, 1, 1, 3, speed, drive, 1)
    np.testing.assert_array_equal(result.actual_change, [[exchange, -exchange]])
    np.testing.assert_array_equal(result.length, [[2 + exchange, 2 - exchange]])
    np.testing.assert_array_equal(result.angle, [3 + exchange])
    np.testing.assert_array_equal(result.angular_velocity, [exchange])
    np.testing.assert_array_equal(result.tension, [loads])
    np.testing.assert_array_equal(result.cable_torque, [loads[0] - loads[1]])
    np.testing.assert_array_equal(result.stop_torque, 0)
    np.testing.assert_array_equal(result.support_reaction, [[-loads[0], -loads[1], 0]])
    np.testing.assert_array_equal(result.position, position - endpoints(dtype, *loads))
    np.testing.assert_array_equal(result.velocity, -endpoints(dtype, *loads))


@pytest.mark.parametrize(('inertia', 'exchange'), [(0.5, 0.25), (1.5, 0.125)])
def test_translating_guides(dtype, inertia, exchange):
    position = np.array([[[3, 0, 0], [3, 1, 0]]], dtype=dtype)
    result = run(position, np.zeros_like(position), 1, 0, [-0.5, 0, 0], [2, 3], 0.5, inertia,
                 0, 0, 0, 1, guide_offset=[[0, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(result.center, [[-0.5, 0, 0]])
    np.testing.assert_array_equal(result.tension, [[1.5 - exchange, 0.5 + exchange]])
    np.testing.assert_array_equal(result.length, [[2 + exchange, 3 - exchange]])
    np.testing.assert_array_equal(result.angular_velocity, [2 * exchange])
    np.testing.assert_array_equal(result.support_reaction, [[-2, 0, 0]])
    np.testing.assert_array_equal(result.velocity.sum(axis=1), result.support_reaction)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize(('lower', 'upper'), [(1.75, 2.5), (1.5, 2.25)])
def test_stop_release(dtype, sign, lower, upper):
    position = endpoints(dtype, 3, 3)
    velocity = np.zeros_like(position)
    length, angle, speed = 2, 0, 0
    for drive, change, stop, loads in [(4, 0.25, -3.25, (0.75, 1.25)), (1, 0, -1.25, (0, 0)),
                                       (-0.5, -0.5, 0, (0, 0))]:
        result = run(position, velocity, 1, 0, 0, length, 1, 1, angle, speed, sign * drive, 1,
                     min_length=lower, max_length=upper)
        np.testing.assert_array_equal(result.actual_change, [[sign * change, -sign * change]])
        np.testing.assert_array_equal(result.angular_velocity, [sign * change])
        np.testing.assert_array_equal(result.stop_torque, [sign * stop])
        np.testing.assert_array_equal(result.tension, [loads[::sign]])
        np.testing.assert_array_equal(result.length.sum(axis=1), [4])
        position, velocity, length = result.position, result.velocity, result.length
        angle, speed = result.angle, result.angular_velocity


def test_no_response(dtype):
    position = endpoints(dtype, 4, 5)
    with np.errstate(all='raise'):
        result = run(position, position, 0, 0, 0, 2, 0.5, 2, 0, 1, 4, 0.5, external_force=position)
    np.testing.assert_array_equal(result.position, position, strict=True)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.reaction, -position, strict=True)
    np.testing.assert_array_equal(result.no_response, [[True, True]])
    np.testing.assert_array_equal(result.tension, 0)
    np.testing.assert_array_equal(result.support_reaction, 0)
    np.testing.assert_array_equal(result.length, [[2.5, 1.5]])
    np.testing.assert_array_equal(result.angular_velocity, [2])


def reference_reference(position, velocity, weights, center, motion, length, radius, inertia, angle, speed, drive,
                        force, offset, step, lower, upper):
    """Enumerate taut sets in force space and solve the three balance equations."""
    hub = center + step * motion
    fixed = weights == 0
    free = np.where(fixed[:, None], position, position + step * velocity + step**2 * weights[:, None] * force)
    span = free - hub - offset
    distance = np.linalg.norm(span, axis=1)
    arm = np.array([radius, -radius])
    for active in itertools.product([False, True], repeat=2):
        if np.any(fixed & active):
            continue
        matrix = np.eye(3)
        rhs = np.zeros(3)
        matrix[2] = [-radius, radius, inertia / step]
        rhs[2] = drive + inertia * speed / step
        for side in np.flatnonzero(active):
            matrix[side, side] = step**2 * weights[side]
            matrix[side, 2] = step * arm[side]
            rhs[side] = distance[side] - length[side]
        solution = np.linalg.solve(matrix, rhs)
        slack = length + step * solution[2] * arm - distance
        if np.all(solution[:2] >= 0) and np.all(fixed | active | (slack >= 0)):
            break
    else:
        raise AssertionError('no feasible taut set')
    rate = solution[2]
    low = max(lower - length[0], length[1] - upper) / (radius * step)
    high = min(upper - length[0], length[1] - lower) / (radius * step)
    omega = min(high, max(low, rate))
    change = arm * step * omega
    available = length + change
    loads = solution[:2].copy()
    if omega != rate:
        for side in np.flatnonzero(~fixed):
            loads[side] = max(distance[side] - available[side], 0) / (weights[side] * step**2)
    pulls = -loads[:, None] * (span / distance[:, None])
    next_velocity = np.where(fixed[:, None], 0, velocity + step * weights[:, None] * (force + pulls))
    torque = arm @ loads
    stop = inertia * (omega - speed) / step - drive - torque if omega != rate else 0
    return (position + step * next_velocity, next_velocity, hub, available, change, angle + step * omega,
            omega, loads, torque, stop, pulls.sum(axis=0), np.where(fixed[:, None], -force, 0), fixed)


def check(name, actual, expected, scale=None):
    assert actual.shape == expected.shape and np.isfinite(actual).all()
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.abs(actual.astype(float) - expected) / bound
    assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_continuous(dtype, count):
    rng = np.random.default_rng(30030)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (count, *shape)).astype(dtype)

    step, lower, upper = 0.75, 0.5, 2.25
    position = sample(-1.5, 1.5, 2, 3)
    velocity = sample(-0.4, 0.4, 2, 3)
    weights = sample(0.75, 1.5, 2)
    weights[1::5, 0] = 0
    weights[2::7, 1] = 0
    center = sample(-0.25, 0.25, 3)
    motion = sample(-0.25, 0.25, 3)
    offset = sample(-0.3, 0.3, 2, 3)
    length = sample(0.75, 2, 2)
    radius, inertia = sample(0.4, 1), sample(0.75, 1.5)
    angle, speed = sample(-1, 1), sample(-1, 1)
    for frame in range(6):
        drive = sample(0.25, 2) * (-1)**frame
        force = sample(-0.75, 0.75, 2, 3)
        inputs = position, velocity, weights, center, motion, length, radius, inertia, angle, speed, drive
        saved = [value.copy() for value in (*inputs, force, offset)]
        result = run(*inputs, step, lower, upper, force, offset)
        for value, old in zip((*inputs, force, offset), saved, strict=True):
            np.testing.assert_array_equal(value, old, strict=True)
        rows = zip(*(value.astype(float) for value in saved), strict=True)
        expected = list(map(np.stack, zip(*(reference_reference(*row, step, lower, upper) for row in rows), strict=True)))
        fixed = expected[-1]
        np.testing.assert_array_equal(result.no_response, fixed, strict=True)
        np.testing.assert_array_equal(result.position[fixed], position[fixed], strict=True)
        np.testing.assert_array_equal(result.velocity[fixed], 0)
        np.testing.assert_array_equal(result.reaction, expected[-2])
        np.testing.assert_array_equal(result.tension[expected[7] == 0], 0)
        np.testing.assert_array_equal(result.stop_torque[expected[9] == 0], 0)
        assert np.all(result.tension >= 0)
        assert np.all((result.length >= lower) & (result.length <= upper))
        for name, value, target in zip(result._fields[:-1], result[:-1], expected[:-1], strict=True):
            assert value.dtype == dtype
            check(name, value, target)
        np.testing.assert_array_equal(result.actual_change[:, 0], -result.actual_change[:, 1])
        check('length ledger', result.length, length.astype(float) + result.actual_change)
        momentum = inertia * (result.angular_velocity - speed)
        check('angular impulse', momentum, step * (drive.astype(float) + result.cable_torque + result.stop_torque),
              step * (abs(drive.astype(float)) + abs(expected[8]) + abs(expected[9])))
        position, velocity, center = result.position, result.velocity, result.center
        length, angle, speed = result.length, result.angle, result.angular_velocity


def _compiled(kernel, data, folder):
    from neuron_sim.cable.supports.cable_dynamic_pulley import kernel as pulley

    from tests.support import compiled

    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        directory = folder / str(batch)
        directory.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(directory),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        count = min(128, data.nenv - batch * 128)
        chunk = []
        for name, field in zip(kernel.writes, outputs, strict=True):
            target = getattr(data, name)
            assert field.dtype == (np.int32 if name == 'no_response' else np.float32)
            if name == 'no_response':
                assert ((field == 0) | (field == 1)).all()
            values = field.reshape(128, *target.shape[1:]).astype(target.dtype, copy=False)
            first = chunks[0][len(chunk)][0] if chunks else values[0]
            np.testing.assert_array_equal(values[count:], np.broadcast_to(first, values[count:].shape))
            chunk.append(values[:count])
        chunks.append(chunk)
    return pulley.CableDynamicPulley(*(np.concatenate(parts) for parts in zip(*chunks, strict=True)))


def _check(actual, expected, inputs):
    fixed = expected.no_response
    np.testing.assert_array_equal(actual.no_response, fixed, strict=True)
    np.testing.assert_array_equal(actual.reaction, expected.reaction, strict=True)
    for name in ('position', 'velocity', 'tension'):
        np.testing.assert_array_equal(getattr(actual, name)[fixed], getattr(expected, name)[fixed], strict=True)
    np.testing.assert_array_equal(actual.actual_change[:, 0], -actual.actual_change[:, 1])
    assert (actual.tension >= 0).all()
    assert (actual.length >= np.asarray(inputs.get('min_length', 0), np.float32)).all()
    assert (actual.length <= np.asarray(inputs.get('max_length', np.inf), np.float32)).all()
    np.testing.assert_allclose(actual.length, inputs['length'] + actual.actual_change, atol=EPS, rtol=EPS)
    dt = inputs['dt']
    weights = np.broadcast_to(inputs['inv_mass'], fixed.shape)
    predicted = inputs['position'] + dt * (inputs['velocity'] + dt * weights[..., None]
                                           * inputs.get('external_force', 0))
    span = predicted - (expected.center[:, None] + inputs.get('guide_offset', 0))
    distance = np.hypot.reduce(span, axis=-1)
    direction = np.divide(span, distance[..., None], out=np.zeros_like(span), where=distance[..., None] > 0)
    scales = {
        'tension': np.divide(distance + expected.length, weights * dt**2, out=np.zeros_like(distance), where=~fixed),
        'cable_torque': inputs['radius'] * expected.tension.sum(axis=1),
        'support_reaction': (abs(direction) * expected.tension[..., None]).sum(axis=1),
        'stop_torque': (abs(inputs['inertia'] * (expected.angular_velocity - inputs['angular_velocity']) / dt)
                        + abs(inputs['drive_torque']) + abs(expected.cable_torque)),
    }
    worst = (0., '', 0)
    for name, got, want in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        scale = np.asarray(scales.get(name, abs(want)), dtype=float)
        ratio = abs(got.astype(float) - want) / (EPS * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    from neuron_sim.cable.supports.cable_dynamic_pulley import kernel as pulley

    kernel = pulley.build()
    assert kernel.reads == pulley.BINDING.reads and kernel.writes == pulley.BINDING.writes
    assert kernel.sbuf_peak <= 212984
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    frame = 0

    def step(inputs):
        nonlocal frame
        expected = reference(**inputs)
        data = pulley._pack(**inputs)
        if request.param == 'trn2':
            actual = _compiled(kernel, data, tmp_path / str(frame))
        else:
            result = kernel.simulate(data)
            actual = pulley.CableDynamicPulley(*(getattr(result, name) for name in kernel.writes))
        _check(actual, expected, inputs)
        frame += 1
        inputs.update({name: getattr(actual, name) for name in STATE})
        return actual

    return step


def _inputs(left, right):
    position = np.array([[[left, 0, 0], [0, right, 0]]], np.float32)
    return dict(position=position, velocity=np.zeros_like(position), inv_mass=1, center=0, center_velocity=0,
                length=2, radius=1, inertia=1, angle=3, angular_velocity=0, drive_torque=0, dt=1)


@pytest.mark.parametrize(('left', 'right', 'drive', 'transfer', 'loads'), [
    (3, 3, 0, 0, (1, 1)), (4, 2.5, 0, .5, (1.5, 1)), (2.5, 4, 0, -.5, (1, 1.5)),
    (0, 3, 0, -.5, (0, .5)), (2.25, 1, .5, .5, (0, 0)), (2, 2, 1, .5, (0, .5)),
])
def test_kernel_balance(advance, left, right, drive, transfer, loads):
    inputs = _inputs(left, right)
    inputs['drive_torque'] = drive
    result = advance(inputs)
    np.testing.assert_allclose(result.actual_change, [[transfer, -transfer]], atol=EPS, rtol=EPS)
    np.testing.assert_allclose(result.tension, [loads], atol=EPS, rtol=EPS)
    np.testing.assert_array_equal(result.stop_torque, 0)


def test_locked_load_swap(advance):
    inputs = _inputs(2, 2)
    inputs.update(min_length=2, max_length=2)
    for loads, drive in [((2, 0), 1), ((0, 3), -1), ((1, 2), 0)]:
        left, right = loads
        inputs.update(external_force=np.array([[left, 0, 0], [0, right, 0]], np.float32), drive_torque=drive)
        before = inputs.copy()
        result = advance(inputs)
        np.testing.assert_array_equal(result.actual_change, 0)
        np.testing.assert_allclose(result.tension, [loads], atol=EPS, rtol=EPS)
        np.testing.assert_allclose(result.stop_torque, right - left - drive, atol=EPS, rtol=EPS)
        wrong = result._replace(support_reaction=-result.support_reaction)
        with pytest.raises(AssertionError, match='support_reaction'):
            _check(wrong, reference(**before), before)


@pytest.mark.parametrize('sign', [-1, 1])
def test_stop_hold_release_reverse(advance, sign):
    inputs = _inputs(3, 3)
    inputs.update(min_length=1.75, max_length=2.5)
    for drive, change, stop in [(4, .25, -3.25), (1, 0, -1.25), (-.5, -.5, 0)]:
        inputs['drive_torque'] = sign * drive
        result = advance(inputs)
        np.testing.assert_allclose(result.angular_velocity, sign * change, atol=EPS, rtol=EPS)
        np.testing.assert_allclose(result.stop_torque, sign * stop, atol=EPS, rtol=EPS)
        np.testing.assert_allclose(result.length.sum(axis=1), 4, atol=EPS, rtol=EPS)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_moving_guides_and_tail(advance, nenv):
    for inputs in _frames(nenv):
        advance(inputs)


def _frames(nenv):
    rng = np.random.default_rng(130)

    def sample(low, high, *shape):
        return rng.uniform(low, high, (nenv, *shape)).astype(np.float32)

    inputs = dict(position=sample(-1.6, 1.6, 2, 3), velocity=sample(-.3, .3, 2, 3), center=sample(-.2, .2, 3),
                  center_velocity=sample(-.25, .25, 3), guide_offset=sample(-.3, .3, 2, 3), length=sample(.8, 2, 2),
                  min_length=[.5, .6], max_length=[2.4, 2.25], radius=sample(.5, 1), inertia=sample(.8, 1.5),
                  angle=sample(-1, 1), angular_velocity=sample(-1, 1))
    for frame, dt in enumerate((.5, .625, .75, .5)):
        weights = sample(.8, 1.5, 2)
        weights[1::5, 0] = 0
        weights[2::7, 1] = 0
        weights[-1, frame % 2] = 0
        inputs.update(inv_mass=weights, dt=dt, drive_torque=(-1)**frame * sample(.5, 3),
                      external_force=sample(-.75, .75, 2, 3))
        yield inputs


@pytest.mark.simulator
def test_nki_public_input_contract():
    from neuron_sim.cable.supports.cable_dynamic_pulley import kernel as pulley

    inputs = _inputs(3, 1)
    _check(pulley.run(**inputs), reference(**inputs), inputs)
    for field, invalid in [('radius', 0), ('inertia', -1), ('dt', np.nan), ('inv_mass', [-1, 1]),
                           ('max_length', 1), ('min_length', 3), ('position', inputs['position'].astype(float))]:
        with pytest.raises(ValueError):
            pulley.run(**(inputs | {field: invalid}))
