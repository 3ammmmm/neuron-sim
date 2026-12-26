"""Closed-form trajectories and product-rule checks for moving point frames.

Compare dynamic point pairs on NKI and a reused trn2 schedule with the reference.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.observation.relative_acceleration_view.reference import relative_acceleration_view
from neuron_sim.sensors.observation.relative_acceleration_view.reference import relative_acceleration_view as reference
from tests.render.export.test_render_basis_exchange import compile_replay


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, nenv=1):
    state = np.zeros((5, nenv, 3, 3), dtype=dtype)
    quat = np.zeros((nenv, 3, 4), dtype=dtype)
    quat[..., 0] = 1
    return state[0], quat, *state[1:]


def check(result, expected, dtype, scale=None):
    for field in result:
        assert field.dtype == dtype and field.shape == (len(expected), 3)
    actual = np.concatenate(result, axis=1).astype(float)
    expected = np.asarray(expected, dtype=float)
    unit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    bound = unit * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual - expected) / bound, initial=0)
    assert ratio <= 1


@pytest.mark.parametrize("rate", [-2, 0, 2])
def test_world_circle(dtype, rate):
    state = frame(dtype)
    state[3][0, 1, 2] = rate
    state[0][0, -1] = np.nan
    points = np.array([[2, -3, 4]], dtype=dtype)
    result = relative_acceleration_view(*state, [-1], [1], -points, points)
    check(result, [[-2 * rate**2, 3 * rate**2, 0, 0, 0, 0]], dtype)


@pytest.mark.parametrize("rate", [-3, 2])
def test_counter_rotation(dtype, rate):
    state = frame(dtype)
    state[3][0, :2, 2] = [rate, -rate]
    point = np.array([[1, 2, 3]], dtype=dtype)
    result = relative_acceleration_view(*state, [0], [1], -point, point)
    check(result, [[-4 * rate**2, -8 * rate**2, 0, 0, 0, 0]], dtype)


def test_common_rigid_motion(dtype):
    pos, quat, vel, omega, acc, alpha = state = frame(dtype)
    quat[0, 1] = [0.5, -0.5, 0.5, 0.5]
    pos[0, 1] = [2, 0, 0]
    omega[:] = [1, 2, -1]
    alpha[:] = [2, -1, 3]
    vel[:] = [1, 3, 2]
    vel[0, 1] += [0, -2, -4]
    acc[:] = [-1, 0, 1]
    acc[0, 1] += [-10, 10, 0]
    point = np.array([[2, -1, 3]], dtype=dtype)
    result = relative_acceleration_view(*state, [0], [1], point, -point)
    check(result, np.zeros((1, 6)), dtype)


def test_eccentric_reference(dtype):
    state = frame(dtype)
    state[0][0, 1] = [3, 2, 0]
    state[5][0, 0, 2] = 2
    point = np.array([[1, -4, 0]], dtype=dtype)
    result = relative_acceleration_view(*state, [0], [1], point, np.zeros_like(point))
    check(result, [[4, -6, 0, 0, 0, -2]], dtype)


def skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def trajectory(state, row, index, point):
    if index == -1:
        zero = np.zeros(3)
        return point.astype(float), zero, zero, zero, zero, np.eye(3), np.zeros((3, 3)), np.zeros((3, 3))
    pos, quat, vel, omega, acc, alpha = (field[row, index].astype(float) for field in state)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    rotation = matrix.reshape(3, 3)
    rate = skew(omega) @ rotation
    second = skew(alpha) @ rotation + skew(omega) @ rate
    return (pos + rotation @ point, vel + rate @ point, acc + second @ point,
            omega, alpha, rotation, rate, second)


@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_independent_trajectories(dtype, nenv):
    rng = np.random.default_rng(510)
    state = frame(dtype, nenv)
    for field in state:
        field[:] = rng.uniform(-1, 1, field.shape)
    state[1][:] /= np.linalg.norm(state[1], axis=-1, keepdims=True)
    refs = (np.arange(nenv) + 1) % 4 - 1
    bodies = (np.arange(nenv, dtype=np.uint16) + 1) % 3
    base, point = rng.uniform(-1, 1, (2, nenv, 3)).astype(dtype)
    for field in (*state, refs, bodies, base, point):
        field.flags.writeable = False
    result = relative_acceleration_view(*state, refs, bodies, base, point)
    expected = np.empty((nenv, 6))
    scale = np.empty_like(expected)
    for row in range(nenv):
        pos, vel, acc, omega, alpha, rotation, rate, second = trajectory(state, row, refs[row], base[row])
        target, speed, accel, spin, change, *_ = trajectory(state, row, bodies[row], point[row])
        linear = np.array([second.T @ (target - pos), 2 * rate.T @ (speed - vel), rotation.T @ (accel - acc)])
        angular = np.array([rate.T @ (spin - omega), rotation.T @ (change - alpha)])
        expected[row] = np.r_[linear.sum(axis=0), angular.sum(axis=0)]
        scale[row] = np.r_[abs(linear).sum(axis=0), abs(angular).sum(axis=0)]
    check(result, expected, dtype, scale)
    for field in result:
        np.testing.assert_array_equal(field[refs == bodies], 0)


@pytest.mark.parametrize("refs,bodies,error", [
    ([-2], [1], IndexError), ([3], [1], IndexError), ([0], [-1], IndexError),
    ([0], [3], IndexError), ([0], [2**64 - 1], IndexError), ([0.5], [1], ValueError),
    ([0], [True], ValueError), ([0, 1], [1], ValueError), ([0], 1, ValueError),
])
def test_bad_ids(refs, bodies, error):
    point = np.zeros((1, 3))
    with pytest.raises(error):
        relative_acceleration_view(*frame(float), refs, bodies, point, point)


@pytest.mark.parametrize("point", [np.zeros(3), np.zeros((1, 2)), np.zeros((1, 3), dtype=np.float32)])
def test_bad_point(point):
    with pytest.raises(ValueError):
        relative_acceleration_view(*frame(float), [0], [1], point, np.zeros((1, 3)))


def sample(nenv):
    rng = np.random.default_rng(151)
    state = frame(np.float32, nenv)
    for field in state:
        field[:] = rng.uniform(-1, 1, field.shape)
    state[1][:] /= np.linalg.norm(state[1], axis=-1, keepdims=True)
    refs = np.arange(nenv) % 4 - 1
    bodies = (np.arange(nenv, dtype=np.uint16) + 1) % 3
    points = rng.uniform(-1, 1, (2, nenv, 3)).astype(np.float32)
    return *state, refs, bodies, *points


def compare(args, batches):
    from neuron_sim.sensors.observation.relative_acceleration_view import kernel
    expected = reference(*args)
    nenv = len(expected.linacc)
    assert len(batches) == (nenv + 127) // 128
    result = []
    for _name, target, parts in zip(expected._fields, expected, zip(*batches, strict=True), strict=True):
        assert all(part.shape == (128, 1, 1, 3) and part.dtype == np.float32 for part in parts)
        value = np.concatenate(parts)[:nenv, 0, 0]
        error = np.abs(value.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(target.astype(float))))
        assert ratio.max() <= 1
        result.append(value)
    return kernel.RelativeAcceleration(*result)


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def run(request, tmp_path_factory):
    from neuron_sim.sensors.observation.relative_acceleration_view import kernel
    program = kernel.build(3)
    launch = program.simulate_batch
    if request.param == 'trn2':
        args = sample(7)
        first, launch = compile_replay(program, kernel.bind(*args), tmp_path_factory.mktemp('acceleration'))
        compare(args, [first])

    def execute(*args):
        data = kernel.bind(*args)
        return compare(args, [launch(*batch) for batch in program.batches(data)])

    return execute


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rebind(run, nenv):
    *state, refs, bodies, base, point = sample(nenv)
    for field in (*state, refs, bodies, base, point):
        field.flags.writeable = False
    first = run(*state, refs, bodies, base, point)
    moved = run(*state, (refs + 1) % 3, bodies, base, point)
    swapped = run(*state, (refs + 1) % 3, (bodies + 1) % 3, base, point)
    shifted = run(*state, (refs + 1) % 3, (bodies + 1) % 3, point, -base)
    assert not np.array_equal(first.angacc, moved.angacc)
    assert not np.array_equal(moved.angacc, swapped.angacc)
    assert not np.array_equal(swapped.linacc, shifted.linacc)
    np.testing.assert_array_equal(swapped.angacc, shifted.angacc)


@pytest.mark.simulator
@pytest.mark.compiled
def test_same_body(run):
    *state, _, bodies, base, point = sample(7)
    result = run(*state, bodies, bodies, base, point)
    for field in result:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_world(run):
    state = frame(np.float32)
    state[3][0, 1, 2] = 2
    for field in state:
        field[0, -1] = np.nan
    point = np.array([[2, -3, 4]], np.float32)
    result = run(*state, [-1], [1], -point, point)
    np.testing.assert_array_equal(result.linacc, [[-8, 12, 0]])
    np.testing.assert_array_equal(result.angacc, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_common_motion(run):
    pos, quat, vel, omega, acc, alpha = state = frame(np.float32)
    quat[0, 0] = [.5, .5, -.5, .5]
    pos[0, 1] = [2, 0, 0]
    omega[:] = [1, 2, -1]
    alpha[:] = [2, -1, 3]
    vel[:] = [1, 3, 2]
    vel[0, 1] += [0, -2, -4]
    acc[:] = [-1, 0, 1]
    acc[0, 1] += [-10, 10, 0]
    point = np.array([[2, -1, 3]], np.float32)
    for field in run(*state, [0], [1], point, -point):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_coriolis(run):
    state = frame(np.float32)
    state[3][0, 0] = [0, 0, 2]
    state[2][0, 1] = [3, 0, 0]
    origin = np.zeros((1, 3), np.float32)
    result = run(*state, [0], [1], origin, origin)
    np.testing.assert_array_equal(result.linacc, [[0, -12, 0]])


@pytest.mark.simulator
def test_nki_interface():
    from neuron_sim.sensors.observation.relative_acceleration_view import kernel
    args = sample(7)
    for value, target in zip(kernel.relative_acceleration_view(*args), reference(*args), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
    assert kernel.relative_acceleration_view(*sample(0)).linacc.shape == (0, 3)
    with pytest.raises(IndexError):
        kernel.bind(*args[:6], np.full(7, 2**32), *args[7:])
    with pytest.raises(ValueError):
        kernel.bind(*args[:-1], args[-1].astype(float))
