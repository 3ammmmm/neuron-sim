"""Closed-form latch trajectories and a dense virtual-work reference.

Exercise the same latch trajectories in NKI and the trn2 compiler simulator.
"""

import math
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_joint_latch.reference import JointLatchResult, run
from tests.support import compiled


def _reference_pair(dtype, hinge, count=1):
    def tile(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    return dict(xpos=tile(np.zeros((2, 3))), xquat=tile([[1, 0, 0, 0]] * 2),
                local_anchor=tile(np.zeros((2, 3))), local_axis=tile([0, 0, 1]), hinge=hinge,
                velocity=tile([[1, 2, -1], [3, 4, 2]]), omega=tile([[2, 4, -1], [6, 8, 2]]),
                inv_mass=tile([1, 2]), inv_inertia=tile([np.eye(3), 2 * np.eye(3)]),
                lock=True, beta=0.25, dt=0.125)


def _pose(pair, value):
    if pair['hinge']:
        pair['xquat'][:, 1, 0] = np.cos(value / 2)
        pair['xquat'][:, 1, 3] = np.sin(value / 2)
    else:
        pair['xpos'][:, 1, 2] = value


def _reference_check(actual, expected):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    peak = ratio.max()
    assert peak <= 1, (peak, ratio.argmax())


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('hinge', [False, True])
@pytest.mark.parametrize('side', [-1, 1])
def test_capture_hold_release_recapture(dtype, hinge, side):
    pair = _reference_pair(dtype, hinge)
    moving = 'omega' if hinge else 'velocity'
    other = 'velocity' if hinge else 'omega'
    for position, lock, capture, target in [(0.5, False, 0, 0), (0.75, True, 1, 0.75),
                                            (1.25, True, 0, 0.75), (0.25, True, 0, 0.75),
                                            (1.5, False, 0, 0), (1.75, True, 1, 1.75)]:
        _pose(pair, position * side)
        pair['lock'] = lock
        result = run(**pair)
        assert result.locked.item() == lock and result.captured.item() == capture
        assert result.no_response.item() != lock
        _reference_check(result.target, [side * target])
        _reference_check(result.coordinate, [side * position])
        error = (position - target) * side if lock else 0
        _reference_check(result.error, [error])
        initial = pair[moving][0, :, 2].astype(float)
        speed = initial[1] - initial[0]
        impulse = -(speed + 2 * error) / 3 if lock else 0
        _reference_check(result.impulse, [impulse])
        updated = getattr(result, moving)
        _reference_check(updated[0, :, 2], initial + np.array([-impulse, 2 * impulse]))
        np.testing.assert_array_equal(updated[:, :, :2], pair[moving][:, :, :2])
        np.testing.assert_array_equal(getattr(result, other), pair[other])
        if not lock:
            assert updated.tobytes() == pair[moving].tobytes() and result.impulse.item() == 0
        pair.update(was_locked=result.locked, target=result.target, velocity=result.velocity, omega=result.omega)
        pair[moving][0, 1, 2] += side


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('side', [-1, 1])
def test_branch_and_quaternion_sign(dtype, side):
    pair = _reference_pair(dtype, True, 2)
    _pose(pair, side * (math.pi - 0.125))
    first = run(**pair)
    _pose(pair, side * (-math.pi + 0.25))
    pair['xquat'][1, 1] *= -1
    result = run(**pair, was_locked=first.locked, target=first.target)
    _reference_check(result.coordinate, [side * (math.pi + 0.25)] * 2)
    _reference_check(result.error, [side * 0.375] * 2)
    _reference_check(result.impulse, [-(3 + side * 0.75) / 3] * 2)
    np.testing.assert_array_equal(result.target, first.target)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('hinge', [False, True])
def test_partial_reset_and_invalidation(dtype, hinge):
    pair = _reference_pair(dtype, hinge, 7)
    _pose(pair, 0.25)
    first = run(**pair)
    _pose(pair, 0.75)
    pair['lock'] = np.array([1, 1, 0, 1, 0, 1, 1], bool)
    valid = np.arange(7) != 3
    pair['dt'] = np.where(valid, 0.125, 0)
    result = run(**pair, was_locked=first.locked, target=first.target, reset=np.arange(7) % 3 == 1, valid=valid)
    np.testing.assert_array_equal(result.captured, [0, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.locked, [1, 1, 0, 0, 0, 1, 1])
    _reference_check(result.target, [0.25, 0.75, 0, 0, 0, 0.25, 0.25])
    pair['lock'] = True
    pair['dt'] = 0.125
    again = run(**pair, was_locked=result.locked, target=result.target)
    np.testing.assert_array_equal(again.captured, [0, 0, 1, 1, 1, 0, 0])
    _reference_check(again.impulse, [-4 / 3, -1, -1, -1, -1, -4 / 3, -4 / 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_history(dtype):
    index = np.arange(129)
    pair = _reference_pair(dtype, index % 2 == 0, len(index))
    pair['lock'] = index % 3 != 0
    pair['xpos'][:, 1, 2] = index / 128
    pair['xquat'][:, 1, 0] = np.cos(index / 256)
    pair['xquat'][:, 1, 3] = np.sin(index / 256)
    result = run(**pair, was_locked=index % 5 != 0, target=-0.5, reset=index % 4 == 0)
    captured = pair['lock'] & ((index % 5 == 0) | (index % 4 == 0))
    target = np.where(captured, index / 128, np.where(pair['lock'], -0.5, 0))
    impulse = np.where(pair['lock'], -(3 + 2 * (index / 128 - target)) / 3, 0)
    for actual, expected in ((result.captured, captured), (result.locked, pair['lock']),
                             (result.no_response, ~pair['lock'])):
        np.testing.assert_array_equal(actual, expected, strict=True)
    _reference_check(result.target, target)
    _reference_check(result.impulse, impulse)
    assert not result.impulse[result.no_response].any()
    for key, applies in [('omega', pair['hinge']), ('velocity', ~pair['hinge'])]:
        expected = pair[key].astype(float)
        expected[applies, :, 2] += impulse[applies, None] * [-1, 2]
        _reference_check(getattr(result, key), expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('hinge', [False, True])
def test_zero_response_then_mobile(dtype, hinge):
    pair = _reference_pair(dtype, hinge)
    _pose(pair, -0.5)
    pair['inv_inertia'][:, :, 2, 2] = 0
    if not hinge:
        pair['inv_mass'][:] = 0
    pair['velocity'][0, 1, 0] = -0.0
    with np.errstate(all='raise'):
        first = run(**pair)
    assert first.locked.item() and first.captured.item() and first.no_response.item()
    assert first.response.item() == first.impulse.item() == 0
    for key in ('velocity', 'omega'):
        assert getattr(first, key).tobytes() == pair[key].tobytes()
    _pose(pair, 0.5)
    pair['inv_mass'][:, 1] = pair['inv_inertia'][:, 1, 2, 2] = 1
    result = run(**pair, was_locked=first.locked, target=first.target)
    _reference_check(result.impulse, [-5])


def _dense(xpos, xquat, local_anchor, local_axis, hinge, velocity, omega, inv_mass, inv_inertia,
           target, beta, dt):
    rotations = np.empty((2, 9))
    for matrix, quat in zip(rotations, xquat, strict=True):
        mujoco.mju_quat2Mat(matrix, quat)
    base, tip = rotations.reshape(2, 3, 3)
    axis = base @ local_axis
    start, end = base @ local_anchor[0], tip @ local_anchor[1]
    separation = xpos[1] + end - xpos[0] - start
    if hinge:
        relative = np.empty(4)
        mujoco.mju_mulQuat(relative, xquat[0] * [1, -1, -1, -1], xquat[1])
        angle = 2 * math.atan2(relative[1:] @ local_axis, relative[0])
        coordinate = target + math.remainder(angle - target, math.tau)
    else:
        coordinate = axis @ separation

    def rate(motion):
        first, spin, second, turn = motion.reshape(4, 3)
        if hinge:
            return axis @ (turn - spin)
        difference = second + np.cross(turn, end) - first - np.cross(spin, start)
        return axis @ difference + np.cross(spin, axis) @ separation

    jacobian = np.array([rate(unit) for unit in np.eye(12)])
    inverse = np.zeros((12, 12))
    for index, offset in enumerate((0, 6)):
        inverse[offset:offset + 3, offset:offset + 3] = inv_mass[index] * np.eye(3)
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[index]
    motion = np.hstack((velocity, omega)).ravel()
    response = jacobian @ inverse @ jacobian
    speed = rate(motion)
    error = coordinate - target
    impulse = (-beta * error / dt - speed) / response
    updated = (motion + inverse @ (jacobian * impulse)).reshape(2, 6)
    return dict(coordinate=coordinate, error=error, speed=speed, response=response, impulse=impulse,
                velocity=updated[:, :3], omega=updated[:, 3:])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('world', [None, 0, 1])
def test_dense_pair(dtype, count, world):
    rng = np.random.default_rng(2801)
    pair = _reference_pair(dtype, np.arange(count) % 2 == 1, count)
    for key in ('velocity', 'omega', 'xpos', 'local_anchor', 'xquat', 'local_axis'):
        values = rng.uniform(-0.5, 0.5, pair[key].shape)
        if key in ('xquat', 'local_axis'):
            values /= np.linalg.norm(values, axis=-1, keepdims=True)
        pair[key][:] = values
    factor = rng.uniform(-0.5, 0.5, (count, 2, 3, 3))
    pair['inv_inertia'][:] = np.eye(3) + factor @ factor.swapaxes(-1, -2)
    pair['inv_mass'][:] = rng.uniform(0.5, 2, (count, 2))
    if world is not None:
        pair['inv_inertia'][:, world] = pair['inv_mass'][:, world] = 0
    for key in ('target', 'beta', 'dt'):
        pair[key] = rng.uniform(0.25, 0.75, count).astype(dtype)
    before = {key: value.copy() for key, value in pair.items() if key != 'lock'}
    rows = [_dense(**{key: value[index].astype(float) for key, value in before.items()}) for index in range(count)]
    with np.errstate(all='raise'):
        result = run(**pair, was_locked=True)
    for key, value in before.items():
        np.testing.assert_array_equal(pair[key], value, strict=True)
    assert result.locked.all() and not result.captured.any() and not result.no_response.any()
    np.testing.assert_array_equal(result.target, before['target'], strict=True)
    for key in rows[0]:
        actual = getattr(result, key)
        assert actual.dtype == dtype
        _reference_check(actual, [row[key] for row in rows])
    if world is not None:
        for key in ('velocity', 'omega'):
            assert getattr(result, key)[:, world].tobytes() == before[key][:, world].tobytes()


def _kernel_pair(count):
    rng = np.random.default_rng(128 + count)

    def random(*shape):
        return rng.uniform(-.5, .5, (count, *shape)).astype(np.float32)

    def unit(*shape):
        values = random(*shape)
        return values / np.linalg.norm(values, axis=-1, keepdims=True)

    def field(value):
        return np.full(count, value, bool if isinstance(value, bool) else np.float32)

    factor = random(2, 3, 3)
    inertia = factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    return dict(xpos=random(2, 3), xquat=unit(2, 4), local_anchor=random(2, 3), velocity=random(2, 3),
                omega=random(2, 3), inv_inertia=inertia, inv_mass=random(2) + 1, local_axis=unit(3),
                hinge=np.arange(count) % 2 == 0, lock=field(True), beta=np.linspace(.1, .32, count, dtype=np.float32),
                dt=np.linspace(.17, .31, count, dtype=np.float32),
                valid=field(True), was_locked=field(False), target=field(0.), reset=field(False))


def _kernel_check(actual, expected, inputs):
    worst = (0., '', 0)
    for name, value, reference in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == reference.shape
        if reference.dtype == bool:
            assert value.dtype == np.int32
            np.testing.assert_array_equal(value, reference)
            continue
        assert value.dtype == reference.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float)))
        ratio = abs(value.astype(float) - reference) / bound
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, index, ratio.max(), value[index], reference[index])
        worst = max(worst, (float(ratio.max()), name, int(index[0])))
    for name in ('velocity', 'omega'):
        fixed = (inputs['inv_mass'] == 0 if name == 'velocity' else (inputs['inv_inertia'] == 0).all(axis=(-1, -2)))
        mask = fixed | expected.no_response[:, None]
        assert getattr(actual, name)[mask].tobytes() == inputs[name][mask].tobytes()
    assert actual.impulse[expected.no_response].tobytes() == expected.impulse[expected.no_response].tobytes()


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.constraint.maximal.maximal_joint_latch import kernel as maximal_joint_latch
    from tests.support.kernel_contract_checks import simulator_only

    leaf = maximal_joint_latch.build()
    assert leaf.writes == JointLatchResult._fields
    if request.param == 'trn2':
        compiler = compiled.fresh()

    def execute(inputs, reference=None):
        count = len(inputs['lock'])
        chunks = []
        for args in leaf.batches(SimpleNamespace(nenv=count, **inputs)):
            if request.param == 'nki':
                with simulator_only():
                    outputs = leaf.simulate_batch(*args)
            else:
                neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=mkdtemp(dir=tmp_path),
                                                       simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            chunks.append(outputs)
        expected = run(**(inputs if reference is None else reference))
        actual = JointLatchResult(*(np.concatenate(parts).reshape(-1, *field.shape[1:])[:count]
                                    for parts, field in zip(zip(*chunks, strict=True), expected, strict=True)))
        _kernel_check(actual, expected, inputs)
        return actual, expected

    return execute


def _advance(inputs, result):
    return dict(inputs, was_locked=result.locked.astype(bool), target=result.target,
                velocity=result.velocity, omega=result.omega)


@pytest.mark.simulator
@pytest.mark.parametrize('hinge', [False, True], ids=['slide', 'hinge'])
def test_history(launch, hinge):
    inputs = _kernel_pair(1)
    inputs['hinge'][:] = hinge
    inputs['local_axis'][:] = [0, 0, 1]
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['local_anchor'][:] = 0
    reference = inputs.copy()
    for position, lock in ((.5, True), (.875, True), (1., False), (-.25, True)):
        inputs['xquat'][:, 1] = [np.cos(position / 2), 0, 0, np.sin(position / 2)]
        inputs['xpos'][:, 1, 2] = position
        inputs['lock'][:] = lock
        actual, expected = launch(inputs, reference)
        inputs, reference = _advance(inputs, actual), _advance(reference, expected)


@pytest.mark.simulator
def test_branch_and_half_turn(launch):
    inputs = _kernel_pair(7)
    inputs['hinge'][:] = True
    inputs['local_axis'][:] = [0, 1, 0]
    inputs['xquat'][:, 0] = [1, 0, 0, 0]
    inputs['xquat'][:, 1] = [0, 0, -1, 0]
    inputs['was_locked'][:4] = True
    inputs['target'][:4] = [3., -3., 3., -3.]
    angles = np.array([-3.1, 3.1, -3.1, 3.1]) / 2
    inputs['xquat'][:4, 1, 0] = np.cos(angles)
    inputs['xquat'][:4, 1, 2] = np.sin(angles)
    inputs['xquat'][2:4, 1] *= -1
    launch(inputs)


@pytest.mark.simulator
def test_reset_invalid_release(launch):
    inputs = _kernel_pair(23)
    inputs['was_locked'][:] = True
    inputs['target'][:] = np.linspace(-1., 1., 23)
    inputs['reset'][::3] = True
    inputs['valid'][1::5] = False
    inputs['dt'][1::5] = 0
    inputs['lock'][2::7] = False
    launch(inputs)


@pytest.mark.simulator
def test_zero_then_mobile(launch):
    inputs = _kernel_pair(8)
    inputs['omega'][::2, 1, 1] = -0.
    static = dict(inputs, inv_mass=np.zeros_like(inputs['inv_mass']), inv_inertia=np.zeros_like(inputs['inv_inertia']))
    actual, expected = launch(static)
    inputs['xpos'][:, 0] += .25
    inputs['xquat'][:, 1] = [1, 0, 0, 0]
    launch(_advance(inputs, actual), _advance(inputs, expected))


@pytest.mark.simulator
@pytest.mark.parametrize('side', [0, 1])
def test_world_endpoint(launch, side):
    inputs = _kernel_pair(17)
    inputs['inv_mass'][:, side] = 0
    inputs['inv_inertia'][:, side] = 0
    inputs['velocity'][:, side, 0] = -0.
    inputs['was_locked'][1::3] = True
    launch(inputs)


@pytest.mark.simulator
def test_mixed_tail_isolation(launch):
    inputs = _kernel_pair(129)
    inputs['was_locked'][::3] = True
    inputs['lock'][1::5] = False
    first, _ = launch(inputs)
    inputs['lock'][-1] = False
    inputs['omega'][-1, 1] += 2
    second, _ = launch(inputs)
    for before, after in zip(first, second, strict=True):
        assert before[:-1].tobytes() == after[:-1].tobytes()
    assert first.locked[-1] and not second.locked[-1]
