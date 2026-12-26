"""Independent world-space replay of joint cache entries.

End-to-end physical launches against independent float32 history streams.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_joint_warmstart.reference import JointFrame, JointHistory, run, save_history
from neuron_sim.constraint.maximal.maximal_joint_warmstart import reference as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, pairs, count=1):
    shape = (count, len(pairs))
    return JointFrame(np.tile(np.arange(len(pairs)), (count, 1)), np.zeros(shape, int),
                      np.broadcast_to(np.array(pairs, int).reshape(-1, 2), (*shape, 2)).copy(),
                      np.ones(shape, bool), np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
                      np.ones((*shape, 6), bool))


def inputs(dtype, joints):
    count = len(joints.valid)
    return dict(arm=np.zeros((*joints.valid.shape, 2, 3), dtype), lower=-np.inf, upper=np.inf,
                inv_mass=np.ones((count, 4), dtype), inv_inertia=np.tile(np.eye(3, dtype=dtype), (count, 4, 1, 1)),
                velocity=np.zeros((count, 4, 6), dtype))


def check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def replay(history, current, arm, lower, upper, inv_mass, inv_inertia, velocity):
    old, impulse = history
    source = np.full(current.valid.shape, -1)
    seed = np.zeros(current.active.shape)
    speed = velocity.astype(float)
    scale = abs(speed)

    def key(joints, index):
        return joints.joint_id[index], joints.joint_type[index], tuple(sorted(joints.body_id[index]))

    for env in range(len(speed)):
        lookup = {}
        for slot in np.flatnonzero(old.valid[env]):
            lookup.setdefault(key(old, (env, slot)), slot)
        for slot in np.flatnonzero(current.valid[env]):
            dest = env, slot
            match = lookup.pop(key(current, dest), None)
            if match is None:
                continue
            source[dest] = match
            prev = env, match
            ends = current.body_id[dest]
            direction = 1 if ends[1] == old.body_id[prev][1] else -1
            for row in np.flatnonzero(current.active[dest]):
                axis = current.frame[dest][row % 3].astype(float)
                offset = 3 if row >= 3 else 0
                value = sum(float(impulse[prev][other]) * (axis @ old.frame[prev][other % 3])
                            for other in range(offset, offset + 3) if old.active[prev][other])
                amount = min(float(upper[dest][row]), max(float(lower[dest][row]), direction * value))
                seed[dest][row] = amount
                for end, body in enumerate(ends):
                    delta = np.zeros(6)
                    vector = (2 * end - 1) * float(amount) * axis
                    if row < 3:
                        dx, dy, dz = arm[dest][end].astype(float)
                        skew = np.array([[0, -dz, dy], [dz, 0, -dx], [-dy, dx, 0]])
                        delta[:3] = inv_mass[env, body] * vector
                        vector = skew @ vector
                    delta[3:] = inv_inertia[env, body] @ vector
                    speed[env, body] += delta
                    scale[env, body] += abs(delta)
    return source, seed, speed, scale


@pytest.mark.parametrize('count', [1, 7, 129])
def test_world_replay(dtype, count):
    rng = np.random.default_rng(5401)
    old = frame(dtype, [(0, 1), (1, 2), (2, 0), (1, 3)], count)
    current = frame(dtype, [(0, 2), (0, 1), (3, 1), (1, 2), (2, 3)], count)
    old.joint_type[:] = [1, 2, 3, 2]
    current.joint_id[:] = [2, 0, 3, 1, 4]
    current.joint_type[:] = [3, 1, 2, 2, 1]
    for joints in (old, current):
        basis = np.linalg.qr(rng.normal(size=joints.frame.shape))[0]
        joints.frame[:] = basis
        joints.active[joints.joint_type == 1] = [1, 1, 1, 0, 0, 0]
        joints.active[joints.joint_type == 2] = [1, 1, 1, 1, 1, 0]
        joints.active[joints.joint_type == 3] = [1, 1, 0, 1, 1, 1]
    current.valid[1::3, 1] = False
    old.valid[2::4, 3] = False
    current.body_id[1::2, 3] = [2, 1]
    old.joint_id[:, 0] += np.arange(count) * 10
    current.joint_id[:, 1] = old.joint_id[:, 0]
    data = inputs(dtype, current)
    for name in ('velocity', 'arm'):
        data[name][:] = rng.normal(scale=0.4, size=data[name].shape)
    data['inv_mass'][:] = rng.uniform(0.2, 2, size=(count, 4))
    factor = rng.normal(scale=0.4, size=(count, 4, 3, 3))
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2)
    data['inv_mass'][:, 3] = data['inv_inertia'][:, 3] = 0
    data['lower'] = rng.uniform(-1, 0, current.active.shape).astype(dtype)
    data['upper'] = rng.uniform(0, 1, current.active.shape).astype(dtype)
    history = JointHistory(old, rng.normal(size=old.active.shape).astype(dtype))
    source, seed, speed, scale = replay(history, current, **data)
    result = run(history, current, **data)
    np.testing.assert_array_equal(result.source, source)
    np.testing.assert_array_equal(result.history.joints.valid, current.valid)
    np.testing.assert_array_equal(result.velocity[:, 3], data['velocity'][:, 3])
    check(result.history.impulse, seed, dtype)
    check(result.velocity, speed, dtype, scale)


def test_swap_rotate_clip(dtype):
    old = frame(dtype, [(1, 0)])
    new = frame(dtype, [(0, 1)])
    new.frame[:] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]
    old.active[..., 1] = False
    new.active[..., 4] = False
    history = JointHistory(old, np.array([[[2, np.nan, -5, 7, 3, -2]]], dtype))
    data = inputs(dtype, new)
    data.update(lower=[-1, 0, -1, -2, 1, -4], upper=3)
    result = run(history, new, **data)
    np.testing.assert_array_equal(result.history.impulse, [[[0, 2, 3, -2, 0, 2]]])
    np.testing.assert_array_equal(result.velocity[0, 1], [-2, 0, 3, 0, -2, 2])
    np.testing.assert_array_equal(result.velocity[0, 0], -result.velocity[0, 1])


def test_shared_once(dtype):
    old = frame(dtype, [(0, 1), (1, 2), (0, 1)])
    old.joint_id[:] = [7, 8, 7]
    new = frame(dtype, [(0, 1), (1, 2), (1, 0)])
    new.joint_id[:] = old.joint_id
    data = inputs(dtype, new)
    data['arm'][0, 0, 1, 2] = 2
    impulse = np.zeros((1, 3, 6), dtype)
    impulse[0, :, 0] = [3, 1, 99]
    result = run(JointHistory(old, impulse), new, **data)
    np.testing.assert_array_equal(result.source, [[0, 1, -1]])
    np.testing.assert_array_equal(result.history.joints.valid, [[True, True, False]])
    np.testing.assert_array_equal(result.velocity[0, :, 0], [-3, 2, 1, 0])
    np.testing.assert_array_equal(result.velocity[0, 1], [2, 0, 0, 0, 6, 0])
    np.testing.assert_array_equal(data['velocity'], 0)


@pytest.mark.parametrize('change', ['type', 'body', 'id', 'disabled', 'rows', 'fixed'])
def test_retirement(dtype, change):
    old = frame(dtype, [(0, 1)])
    new = frame(dtype, [(0, 1)])
    history = save_history(old, np.ones((1, 1, 6), dtype))
    data = inputs(dtype, new)
    data['velocity'][:] = 2
    if change == 'type':
        new.joint_type[:] = 1
    elif change == 'body':
        new.body_id[:] = [2, 0]
    elif change == 'id':
        new.joint_id[:] = 3
    elif change == 'disabled':
        new.valid[:] = False
        new.body_id[:] = -1
        new.frame[:] = np.nan
    elif change == 'rows':
        new.active[:] = False
    else:
        data['inv_mass'][:] = data['inv_inertia'][:] = 0
    result = run(history, new, **data)
    np.testing.assert_array_equal(result.source, -1)
    np.testing.assert_array_equal(result.velocity, 2)
    np.testing.assert_array_equal(result.history.impulse, 0)
    np.testing.assert_array_equal(result.history.joints.valid, change in ('type', 'body', 'id'))
    again = run(result.history, old, **inputs(dtype, old))
    np.testing.assert_array_equal(again.source, -1)
    np.testing.assert_array_equal(again.velocity, 0)


def test_commit_and_reactivate(dtype):
    old = frame(dtype, [])
    new = frame(dtype, [(0, 1)])
    new.active[..., 2] = False
    empty = save_history(old, np.empty((1, 0, 6), dtype))
    cold = run(empty, new, **inputs(dtype, new))
    np.testing.assert_array_equal(cold.source, -1)
    totals = np.arange(6, dtype=dtype).reshape(1, 1, 6)
    solved = save_history(cold.history.joints, totals)
    totals[:] = 99
    new.active[:] = True
    new.body_id[:] = [1, 0]
    warm = run(solved, new, **inputs(dtype, new))
    np.testing.assert_array_equal(warm.history.impulse, [[[0, -1, 0, -3, -4, -5]]])
    new.frame[:] = np.nan
    np.testing.assert_array_equal(warm.history.joints.frame[0, 0], np.eye(3))
    retired = run(warm.history, old, **inputs(dtype, old))
    assert retired.history.impulse.shape == (1, 0, 6)


def test_next_frame_uses_clipped_history(dtype):
    first = frame(dtype, [(0, 1)])
    second = frame(dtype, [(1, 0)])
    second.frame[:] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    second.active[..., 1] = False
    history = save_history(first, np.array([[[1, 2, 3, -4, -5, -6]]], dtype))
    data = inputs(dtype, second)
    data.update(lower=-2, upper=5)
    start = run(history, second, **data)
    np.testing.assert_array_equal(start.history.impulse, [[[-2, 0, -2, 5, 4, 5]]])
    second.body_id[:] = 0
    second.frame[:] = np.nan
    third = run(start.history, first, **inputs(dtype, first))
    np.testing.assert_array_equal(third.source, 0)
    np.testing.assert_array_equal(third.velocity[0, 1], [0, 2, 2, -4, -5, -5])
    np.testing.assert_array_equal(history.impulse, [[[1, 2, 3, -4, -5, -6]]])


def test_composite_key_and_invalid_padding(dtype):
    old = frame(dtype, [(0, 1), (0, 1), (1, 2), (1, 2)])
    old.joint_id[:] = 42
    old.joint_type[:] = [0, 1, 0, 0]
    old.valid[0, 2] = False
    old.frame[0, 2] = np.nan
    values = np.zeros((1, 4, 6), dtype)
    values[0, :, 0] = [1, 2, np.nan, 3]
    new = frame(dtype, [(2, 1), (0, 1), (1, 0), (1, 2)])
    new.joint_id[:] = 42
    new.joint_type[:] = [0, 1, 0, 0]
    new.valid[0, 0] = False
    result = run(save_history(old, values), new, **inputs(dtype, new))
    np.testing.assert_array_equal(result.source, [[-1, 1, 0, 3]])
    np.testing.assert_array_equal(result.history.impulse[..., 0], [[0, 2, -1, 3]])
    np.testing.assert_array_equal(result.velocity[..., 0], [[-3, 0, 3, 0]])


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launches(request, monkeypatch, tmp_path):
    import nki

    from neuron_sim.runtime import conv as _conv

    calls = []
    if request.param == 'nki':
        simulate = nki.simulate

        def trace(function):
            execute = simulate(function)

            def launch(*args):
                outputs = execute(*args)
                calls.append(function)
                return outputs

            return launch

        monkeypatch.setattr(nki, 'simulate', trace)
    else:
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled_support.fresh()

        def compiled(leaf, *args):
            folder = tmp_path / str(len(calls))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            counts = compiler.instruction_counts(folder)
            assert counts['COPY_PREDICATED'] and counts['TENSOR_TENSOR']
            assert leaf.instructions['DMA'] == len(args) + len(outputs)
            assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
            calls.append(leaf.function)
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)
    return calls


def _frame(count):
    shape = (count, 3)
    return numpy_ref.JointFrame(np.tile([10, 11, 12], (count, 1)), np.tile([2, 1, 2], (count, 1)),
                           np.tile([[0, 1], [1, 2], [3, 1]], (count, 1, 1)), np.ones(shape, bool),
                           np.tile(np.eye(3, dtype=np.float32), (*shape, 1, 1)), np.ones((*shape, 6), bool))


def _check(actual, expected, unchanged):
    np.testing.assert_array_equal(actual.source, expected.source, strict=True)
    for got, ref in zip(actual.history.joints, expected.history.joints, strict=True):
        np.testing.assert_array_equal(got, ref, strict=True)
    for got, ref in ((actual.history.impulse, expected.history.impulse), (actual.velocity, expected.velocity)):
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        assert np.isfinite(got).all()
        ratio = np.max(abs(got.astype(float) - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref.astype(float)))))
        assert ratio <= 1
    np.testing.assert_array_equal(actual.velocity.view('u4')[unchanged], expected.velocity.view('u4')[unchanged])
    inactive = ~expected.history.joints.active | (expected.source[..., None] < 0)
    np.testing.assert_array_equal(actual.history.impulse.view('u4')[inactive], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', [
    ('shared', 1), ('rotate', 7), ('shuffle', 129), ('identity', 7), ('duplicates', 7),
    ('retire', 7), ('fixed', 7), ('empty', 1), ('resize', 7), ('feedback', 7),
])
def test_replay(launches, case, count):
    from neuron_sim.constraint.maximal.maximal_joint_warmstart import kernel as device

    rng = np.random.default_rng(154 + count)
    old, current = _frame(count), _frame(count)

    def sample(*shape):
        return rng.uniform(-.6, .6, (count, *shape)).astype(np.float32)

    impulse, arm, velocity = sample(3, 6), sample(3, 2, 3), sample(4, 6)
    mass = np.ones((count, 4), np.float32)
    inertia = np.tile(np.eye(3, dtype=np.float32), (count, 4, 1, 1))
    lower, upper = -np.inf, np.inf
    if case == 'shared':
        impulse.fill(0)
        impulse[0, :, 0] = [3, 1, 4]
        velocity.fill(0)
        arm.fill(0)
        arm[0, 0, 1, 2] = 2
    elif case in ('rotate', 'shuffle', 'feedback'):
        old.frame[:] = np.linalg.qr(sample(3, 3, 3))[0]
        current.frame[:] = np.linalg.qr(sample(3, 3, 3))[0]
        current.body_id[:, ::2] = current.body_id[:, ::2, ::-1].copy()
        old.active[..., 1::3] = False
        impulse[~old.active] = np.nan
        current.active[..., 2::3] = False
        lower, upper = [-.2, 0, .1, -.4, -.25, -.3], .32
        factor = sample(4, 3, 3)
        inertia = factor @ factor.swapaxes(-2, -1)
        mass[:] = abs(sample(4))
        if case == 'shuffle':
            order = rng.random((count, 3)).argsort(axis=1)
            index = np.arange(count)[:, None], order
            old = numpy_ref.JointFrame(*(field[index] for field in old))
            impulse = impulse[index]
            old.valid[::3, 1] = False
            current.valid[1::3, 2] = False
    elif case == 'identity':
        old.joint_id[:, 0] = 2**24
        current.joint_id[:, 0] = 2**24 + 1
        old.joint_type[:, 1] = 2**30
        current.joint_type[:, 1] = 2**30 + 1
        current.body_id[:, 2] = [3, 0]
        lower = .25
    elif case == 'duplicates':
        for record in (old, current):
            record.joint_id[:, 2] = 10
            record.body_id[:, 2] = [1, 0]
        old.valid[::2, 0] = False
        current.valid[1::3, 0] = False
    elif case == 'retire':
        current.valid[:, 0] = False
        current.body_id[:, 0] = -1
        current.frame[:, 0] = arm[:, 0] = np.nan
        current.joint_id[:, 1] = -1
        current.active[:, 2] = False
    elif case == 'fixed':
        velocity[..., 0] = -0.
        mass[:] = 0
        inertia[:, :2] = 0
        mass[:, 3] = 1
        inertia[:, 3] = 0
    elif case in ('empty', 'resize'):
        size = 0 if case == 'empty' else 2
        old = numpy_ref.JointFrame(*(field[:, :size] for field in old))
        impulse = impulse[:, :size]
    reference = numpy_ref.JointHistory(old, impulse)
    history = numpy_ref.JointHistory(numpy_ref.JointFrame(*(field.copy() for field in old)), impulse.copy())
    for step in range(3 if case == 'feedback' else 1):
        if step:
            current = numpy_ref.JointFrame(*(np.roll(field, 1, axis=1) for field in current))
            current.body_id[:] = current.body_id[..., ::-1].copy()
            current.frame[:] = np.linalg.qr(sample(3, 3, 3))[0]
            current.valid[:, 0] = step == 2
            current.active[:] = True
            lower, upper = -.8, .8
        args = current, arm, lower, upper, mass, inertia, velocity
        expected = numpy_ref.run(reference, *args)
        before = (*history.joints, history.impulse, *current, velocity)
        copies = [field.copy() for field in before]
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
            actual = device.run(history, *args)
        assert len(launches) == (step + 1) * ((count + 127) // 128)
        _check(actual, expected, expected.velocity == velocity)
        for original, copy in zip(before, copies, strict=True):
            np.testing.assert_array_equal(original, copy)
        for output in (*actual.history.joints, actual.history.impulse, actual.velocity):
            assert not any(np.shares_memory(output, field) for field in before)
        if case == 'shared':
            np.testing.assert_array_equal(actual.velocity[0, 1], [6, 0, 0, 0, 6, 0])
        history, reference = actual.history, expected.history


def _envs(result, envs):
    """The rows of a warm-start result that belong to the given environments."""
    joints = numpy_ref.JointFrame(*(field[envs] for field in result.history.joints))
    history = numpy_ref.JointHistory(joints, result.history.impulse[envs])
    return SimpleNamespace(source=result.source[envs], velocity=result.velocity[envs], history=history)


@pytest.mark.simulator
def test_replay_keeps_diverged_impulse(launches):
    """A NaN carried impulse on an active row stays NaN through the clip, as in the reference."""
    from neuron_sim.constraint.maximal.maximal_joint_warmstart import kernel as device

    count = 7
    rng = np.random.default_rng(161)
    old, current = _frame(count), _frame(count)

    def sample(*shape):
        return rng.uniform(-.6, .6, (count, *shape)).astype(np.float32)

    impulse, arm, velocity = sample(3, 6), sample(3, 2, 3), sample(4, 6)
    impulse[0, 0, 0] = np.nan
    mass = np.ones((count, 4), np.float32)
    inertia = np.tile(np.eye(3, dtype=np.float32), (count, 4, 1, 1))
    args = current, arm, -.3, .3, mass, inertia, velocity
    expected = numpy_ref.run(numpy_ref.JointHistory(old, impulse), *args)
    history = numpy_ref.JointHistory(numpy_ref.JointFrame(*(field.copy() for field in old)), impulse.copy())
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
        actual = device.run(history, *args)
    assert len(launches) == 1
    np.testing.assert_array_equal(actual.source, expected.source, strict=True)
    lost = np.isnan(expected.history.impulse)
    assert lost[0].any() and not lost[1:].any()
    np.testing.assert_array_equal(np.isnan(actual.history.impulse), lost)
    np.testing.assert_array_equal(np.isnan(actual.velocity), np.isnan(expected.velocity))
    rest = slice(1, None)
    _check(_envs(actual, rest), _envs(expected, rest), (expected.velocity == velocity)[rest])
