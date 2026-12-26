"""Planar geometry and angular momentum reference, independent of the 3-D sweeps."""

import numpy as np
import pytest

from tests.support.cases import loop_step_reference as loop

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])
PATHS = np.array([[False, False], [True, False], [True, True], [False, True]])
LINKS = [(0, 1), (0, 2), (1, 2), (2, 1)]


def _plane(vector):
    return vector[..., 1].astype(float) + 1j * vector[..., 2].astype(float)


def _xyz(value):
    return np.stack((np.zeros_like(value.real), value.real, value.imag), axis=-1)


def _state(position, angle, velocity, spin):
    zero = np.zeros_like(angle)
    quat = np.stack((np.cos(angle / 2), np.sin(angle / 2), zero, zero), axis=-1)
    return loop.State(_xyz(position), quat, _xyz(velocity), np.stack((spin, zero, zero), axis=-1))


def _expected(previous, frame, paths):
    time = frame / 32
    position = _plane(previous.xpos)
    angle = 2 * np.arctan2(previous.xquat[..., 1].astype(float), previous.xquat[..., 0].astype(float))
    velocity = _plane(previous.velocity)
    spin = previous.omega[..., 0].astype(float)
    position[:, 0], angle[:, 0] = time**2 - 0.25j * time, time * (0.5 + time)
    velocity[:, 0], spin[:, 0] = 2 * time - 0.25j, 0.5 + 2 * time
    velocity[:, 1:] += np.array([2 - 3j, -1 - 2j]) / 32
    spin[:, 1:] += np.array([-2, 4]) / 32
    position[:, 1:] += velocity[:, 1:] / 32
    angle[:, 1:] += spin[:, 1:] / 32
    free = _state(position, angle, velocity, spin)

    base = np.exp(1j * angle[:, :1]) * [-0.5, 0.5]
    pin = position[:, :1] + base
    pin_speed = velocity[:, :1] + 1j * spin[:, :1] * base
    offsets = np.array([1 + 1j, -1 + 1j]) / 4
    closed = paths.any(axis=1)
    angle[closed, 1:] = angle[closed, :1]
    for env in np.flatnonzero(~closed):
        for body, offset in enumerate(offsets, start=1):
            center, theta = position[env, body], angle[env, body]
            for _ in range(6):
                radius = offset * np.exp(1j * theta)
                gap = center - radius - pin[env, body - 1]
                turn = (radius.conjugate() * gap).imag / (1 / 8 + abs(offset)**2)
                center += 1j * radius * turn - gap
                theta += turn
            angle[env, body] = theta
    radius = offsets * np.exp(1j * angle[:, 1:])
    position[:, 1:] = pin + radius
    momentum = spin[:, 1:] / 8 + (radius.conj() * (velocity[:, 1:] - pin_speed)).imag
    spin[:, 1:] = momentum / (1 / 8 + abs(offsets)**2)
    spin[closed, 1:] = spin[closed, :1]
    velocity[:, 1:] = pin_speed + 1j * spin[:, 1:] * radius
    tips = pin + 2 * radius
    tip_speed = pin_speed + 2j * spin[:, 1:] * radius

    def ends(root, tip):
        return _xyz(np.stack((root[:, [0, 0]], root[:, [1, 1]], tip, tip[:, ::-1]), axis=1))

    return free, _state(position, angle, velocity, spin), ends(pin, tips), ends(pin_speed, tip_speed)


def _check(actual, expected, label, terms=None, steps=1):
    assert actual.shape == expected.shape
    scale = abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * steps * (1 + scale)
    ratio = np.max(abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, (label, ratio)


def _verify(result, previous, frame, paths):
    free, state, points, speeds = _expected(previous, frame, paths)
    indices = [LINKS.index(tuple(edge)) for edge in result.edges]
    assert sorted(indices) == list(range(4))
    active = np.column_stack((np.ones((len(paths), 2), bool), paths))[:, indices]
    np.testing.assert_array_equal(result.valid, active, strict=True, err_msg='active edges')
    for stage, got, want in [('free', result.free, free), ('final', result.state, state)]:
        for name, actual, expected in zip(loop.State._fields, got, want, strict=True):
            assert actual.dtype == result.free.xpos.dtype
            np.testing.assert_array_equal(actual[:, 0], expected[:, 0].astype(actual.dtype), err_msg='support')
            _check(actual, expected, f'{stage} {name}')
    _check(result.points, points[:, indices], 'anchor position')
    _check(result.speeds, speeds[:, indices], 'anchor velocity')
    _check(result.position_error, points[:, indices, 1] - points[:, indices, 0], 'position residual')
    _check(result.velocity_error, np.zeros_like(result.velocity_error), 'velocity residual')
    np.testing.assert_array_equal(result.velocity_error[~active], 0)


@pytest.mark.parametrize('switch', [False, True])
def test_continuous_loop(dtype, switch):
    initial = actual = expected = loop.initial_state(dtype, len(PATHS))
    variation = [np.zeros_like(field, dtype=float) for field in initial]
    assert np.all(np.linalg.norm(actual.xpos[:, 1] - actual.xpos[:, 2] + [0, 0.5, 0], axis=1) > 0)
    for frame in range(1, 9):
        paths = np.roll(PATHS, frame - 1 if switch else 0, axis=0)
        result = loop.loop_step(actual, frame, paths)
        assert result.state.xpos.dtype == dtype
        _verify(result, actual, frame, paths)
        next_state = _expected(expected, frame, paths)[1]
        for change, start, old, new, got in zip(variation, initial, expected, next_state, result.state, strict=True):
            change += abs(new - old)
            _check(got - start, new - start, 'cumulative change', change, frame)
        expected = next_state
        actual = result.state
        opened = ~paths.any(axis=1)
        for field in (result.points, result.speeds):
            gap = np.linalg.norm(field[:, 2, 1] - field[:, 2, 0], axis=-1)
            assert gap[opened].min() > gap[~opened].max()


def test_equivalent_order(dtype):
    first = second = loop.initial_state(dtype, len(PATHS))
    for frame in range(1, 5):
        forward = loop.loop_step(first, frame, PATHS)
        reverse = loop.loop_step(second, frame, PATHS, (3, 1, 2, 0))
        _verify(reverse, second, frame, PATHS)
        _verify(forward, first, frame, PATHS)
        first, second = forward.state, reverse.state
        for original, reordered in zip(first, second, strict=True):
            _check(reordered, original.astype(float), 'order')
            _check(original[2:], np.repeat(original[1:2].astype(float), 2, axis=0), 'redundancy')


@pytest.mark.parametrize(('fault', 'message'), [('missing', 'final xpos'), ('pose_only', 'final velocity'),
                                                ('stale', 'support')])
def test_reject_broken_loop(dtype, fault, message, monkeypatch):
    paths = PATHS[1:2]
    initial = loop.initial_state(dtype, 1)
    previous = loop.loop_step(initial, 1, paths).state
    if fault == 'stale':
        support = loop.support
        monkeypatch.setattr(loop, 'support', lambda dtype, frame: support(dtype, frame - 1))
    elif fault == 'pose_only':
        project = loop.maximal_loop_velocity.run

        def no_velocity(*args, **kwargs):
            return project(*args, **kwargs)._replace(velocity=args[2], omega=args[3])

        monkeypatch.setattr(loop.maximal_loop_velocity, 'run', no_velocity)
    else:
        for module in (loop.maximal_position_projection, loop.maximal_loop_velocity):
            def omit(*args, run=module.run, valid, **kwargs):
                return run(*args, valid=valid & (args[6] == 0).any(axis=1), **kwargs)

            monkeypatch.setattr(module, 'run', omit)
    broken = loop.loop_step(previous, 2, paths)
    with pytest.raises(AssertionError, match=message):
        _verify(broken, previous, 2, paths)
