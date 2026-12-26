"""Exercise the physical pair ABI, including resubmission and poisoned padding.

Both submissions also run through the trn2 compiler's instruction simulator.
Independent world-frame rigid-body Jacobian checks for the pair projection.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_ball_joint import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_ball_joint.reference import run
from tests.support.fixtures import assert_fields

LIMIT = 1.9073486e-06
FIELDS = numpy_ref.BallJointResult._fields


def _frame(count):
    data = _inputs(np.float32, count)
    data['omega'][0, 1] = -data['omega'][0, 0]
    if count >= 7:
        for key in ('inv_mass', 'inv_inertia'):
            data[key][1, 0] = 0
            data[key][2, 1] = 0
            data[key][3] = 0
        data['inv_mass'][4] = 0
        data['inv_inertia'][4, 1] = 0
        data['valid'][5] = False
        data['dt'][5] = 0
        data['local_anchor'][6] = 0
    if count > 128:
        data['valid'][126:129] = False
        data['xpos'][126, 0, 1] = np.nan
        data['velocity'][127, 1, 2] = np.inf
    return data


def _submit(kernel, launch, data):
    count = len(data['valid'])
    parts = []
    for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
        size = 128 * kernel.G
        used = min(count - batch * size, size)
        result = launch(kernel, args)
        assert len(result) == len(FIELDS)
        for value, shape in zip(result, ((2, 3), (1, 3), (1, 3), (3, 3), (1, 3), (2, 3), (2, 3), (1, 1)), strict=True):
            assert value.shape == (128, kernel.G, *shape)
        assert result[-1].dtype == np.int32
        assert all(value.dtype == np.float32 for value in result[:-1])
        if used < size:
            alternate = tuple(value.copy() for value in args)
            for value in alternate[:-1]:
                value.reshape(size, -1)[used:] = 0
            alternate[-1].reshape(size, -1)[used:] = 0
            alternate[0].reshape(size, -1)[used:] = np.nan
            replay = launch(kernel, alternate)
            for original, changed in zip(result, replay, strict=True):
                np.testing.assert_array_equal(original.reshape(size, -1)[:used].view(np.uint32),
                                              changed.reshape(size, -1)[:used].view(np.uint32))
            np.testing.assert_array_equal(replay[-1].ravel()[used:], 1)
        parts.append([value.reshape(size, -1)[:used] for value in result])
    return numpy_ref.BallJointResult(*(np.concatenate(group).reshape(count, *tail) for group, tail in zip(
        zip(*parts, strict=True), ((2, 3), (3,), (3,), (3, 3), (3,), (2, 3), (2, 3), ()), strict=True)))


def frames(count, launch, group=1):
    from neuron_sim.constraint.maximal.maximal_ball_joint import kernel as joint

    kernel = joint.build(G=group)
    assert kernel.reads == tuple(_inputs(np.float32, 1)) and kernel.writes == FIELDS
    data = _frame(count)
    first = _submit(kernel, launch, data)
    second = dict(data, velocity=first.velocity, omega=first.omega,
                  local_anchor=np.roll(-data['local_anchor'], 1, axis=-1),
                  valid=data['valid'].copy(), dt=data['dt'].copy())
    if count >= 7:
        second['valid'][5] = True
        second['dt'][5] = 0.05
        second['valid'][6] = False
    if count > 128:
        second['valid'][128] = True
    return [(data, first), (second, _submit(kernel, launch, second))]


def _compare(actual, expected, label):
    if actual.dtype == np.int32:
        np.testing.assert_array_equal(actual, expected)
        return
    for category in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(category(actual), category(expected))
    finite = np.isfinite(expected)
    ratio = np.zeros(expected.shape)
    reference = expected[finite].astype(np.float64)
    ratio[finite] = abs(actual[finite] - reference) / (1 + abs(reference))
    index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
    assert ratio[index] <= LIMIT, (label, index, actual[index], expected[index], ratio[index])


def check_field(records, field):
    for frame, (data, result) in enumerate(records):
        expected = numpy_ref.run(**data)
        value = getattr(result, field)
        label = (len(value), frame, field)
        _compare(value, getattr(expected, field), label)
        if field == 'impulse':
            np.testing.assert_array_equal(value[expected.no_response], 0)
        if field in ('velocity', 'omega'):
            fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
            unchanged = fixed | expected.no_response[:, None]
            np.testing.assert_array_equal(value[unchanged], data[field][unchanged])
        if field == 'no_response' and len(value) >= 7:
            np.testing.assert_array_equal(value[:7], [0, 0, 0, 1, 1, 1 - frame, frame])
            if len(value) > 128:
                assert value[128] == 1 - frame


def simulate(kernel, args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


@pytest.fixture(scope='module', params=[1, 7, 129])
def simulated(request):
    return frames(request.param, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('field', FIELDS)
def test_projection(simulated, field):
    check_field(simulated, field)


@pytest.mark.simulator
def test_jacobian(simulated):
    for frame, (data, result) in enumerate(simulated):
        rows = [_reference(**{name: value[index].astype(np.float64) for name, value in data.items()})
                for index in range(min(7, len(result.error)))]
        for field, actual, expected in zip(FIELDS, result, zip(*rows, strict=True), strict=True):
            _compare(actual[:len(rows)], np.asarray(expected), ('jacobian', frame, field))


@pytest.mark.simulator
def test_multiple_groups():
    records = frames(129, simulate, group=2)
    for field in FIELDS:
        check_field(records, field)


@pytest.mark.simulator
def test_resident_ownership():
    from neuron_sim.constraint.maximal.maximal_ball_joint import kernel as joint
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(1)
    inputs = [cx.temp(*shape) for shape in joint.INPUTS]
    outputs = joint.emit(cx, *inputs)
    assert cx.instructions['DMA'] == 0
    assert len({tile.slot for tile in inputs + list(outputs)}) == len(inputs) + len(outputs)
    for tile in (*inputs, *outputs):
        cx.release(tile)
    assert cx.live == 0


@pytest.fixture(scope='module', params=[1, 7, 129])
def compiled(request, tmp_path_factory):
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    root = tmp_path_factory.mktemp('ball_joint')
    launches = count()

    def launch(kernel, args):
        folder = root / str(next(launches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = compiler.instruction_counts(str(folder))
        assert stats['TENSOR_TENSOR'] and stats['ACTIVATE']
        return outputs

    return frames(request.param, launch)


@pytest.mark.compiled
@pytest.mark.parametrize('field', FIELDS)
def test_compiled_projection(compiled, field):
    check_field(compiled, field)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    return matrix.reshape(3, 3)


def _inputs(dtype, count=7):
    rng = np.random.default_rng(17031)
    shape = (count, 2, 3)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    frame = np.array([[_rotation(body) for body in pair] for pair in quat])
    inertia = frame @ np.diag([0.4, 1.2, 2.1]) @ frame.swapaxes(-1, -2)
    arrays = dict(xpos=rng.normal(size=shape), xquat=quat, local_anchor=rng.uniform(-0.6, 0.6, shape),
                  velocity=rng.normal(size=shape), omega=rng.normal(size=shape), inv_inertia=inertia,
                  inv_mass=rng.uniform(0.4, 1.6, (count, 2)), beta=rng.uniform(0, 0.1, count),
                  dt=rng.uniform(0.04, 0.1, count))
    return {name: value.astype(dtype) for name, value in arrays.items()} | {'valid': np.ones(count, bool)}


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    jac = np.zeros((3, 12))
    inverse = np.zeros((12, 12))
    anchors = xpos.copy()
    for body, sign in enumerate((-1, 1)):
        offset = _rotation(xquat[body]) @ local_anchor[body]
        anchors[body] += offset
        first, second, third = offset
        angular = np.array([[0, third, -second], [-third, 0, first], [second, -first, 0]])
        start = 6 * body
        linear_block = slice(start, start + 3)
        angular_block = slice(start + 3, start + 6)
        jac[:, start:start + 6] = sign * np.hstack((np.eye(3), angular))
        inverse[linear_block, linear_block] = inv_mass[body] * np.eye(3)
        inverse[angular_block, angular_block] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    error = anchors[1] - anchors[0]
    relative = jac @ twist
    response = jac @ inverse @ jac.T
    inactive = not valid or np.linalg.matrix_rank(response) < 3
    impulse = np.zeros(3) if inactive else np.linalg.solve(response, -relative - beta * error / dt)
    result = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    return anchors, error, relative, response, impulse, result[:, :3], result[:, 3:], inactive


def _close(actual, reference):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': reference}, 'solve_m', dtype=actual.dtype)


def _check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    rows = [_reference(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
            for index in range(len(inputs['valid']))]
    result = run(**inputs)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    for actual, expected in zip(result, zip(*rows, strict=True), strict=True):
        assert actual.dtype == (np.bool_ if actual is result.no_response else inputs['xpos'].dtype)
        _close(actual, np.asarray(expected))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_eccentric_world_inertia(dtype, count):
    _check(_inputs(dtype, count))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_center_anchors(dtype):
    inputs = _inputs(dtype)
    inputs['local_anchor'].fill(0)
    result = _check(inputs)
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:, fixed] = 0
    inputs['inv_inertia'][:, fixed] = 0
    result = _check(inputs)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[:, fixed], inputs[field][:, fixed])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_static_singular_disabled(dtype):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:3] = 0
    inputs['inv_inertia'][0] = 0
    inputs['inv_inertia'][1, 1] = 0
    inputs['valid'][3] = False
    inputs['dt'][3] = 0
    with np.errstate(all='raise'):
        result = _check(inputs)
    mask = np.array([True, True, False, True, False, False, False])
    np.testing.assert_array_equal(result.no_response, mask)
    np.testing.assert_array_equal(result.impulse[mask], 0)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[mask], inputs[field][mask])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rank', [1, 2])
def test_rotation_only_single_end(dtype, rank):
    inputs = _inputs(dtype, 129)
    inputs['inv_mass'].fill(0)
    axes = np.random.default_rng(124).normal(size=(129, 3, rank)).astype(dtype)
    inputs['inv_inertia'][:, 0] = axes @ axes.swapaxes(-1, -2)
    inputs['inv_inertia'][:, 1] = 0
    result = run(**inputs)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, inputs['velocity'])
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_position_only(dtype):
    inputs = _inputs(dtype)
    inputs['velocity'].fill(0)
    inputs['omega'].fill(0)
    inputs['beta'][0] = 0
    result = _check(inputs)
    np.testing.assert_array_equal(result.impulse[0], 0)
    assert not result.no_response.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_anisotropic_full_rank(dtype):
    inputs = _inputs(dtype, 1)
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['local_anchor'][:] = [[1, 0, 0], [0, 0, 0]]
    inputs['inv_mass'][:] = np.sqrt(np.finfo(dtype).eps) / 2
    inputs['inv_inertia'][:] = np.diag([0, 0, 1])
    result = _check(inputs)
    assert not result.no_response[0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_spin_only(dtype):
    inputs = _inputs(dtype)
    inputs['velocity'].fill(0)
    inputs['beta'].fill(0)
    _check(inputs)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('rotate', [False, True])
def test_world_frame(dtype, rotate):
    inputs = _inputs(dtype)
    original = _check(inputs)
    rotation = np.eye(3, dtype=dtype)
    shift = np.array([1, -2, 0.5], dtype=dtype)
    if rotate:
        shift.fill(0)
        quat = np.array([0.5, 0.5, 0.5, 0.5])
        rotation = _rotation(quat).astype(dtype)
        for pair in inputs['xquat']:
            for body in pair:
                product = np.empty(4)
                mujoco.mju_mulQuat(product, quat, body.astype(np.float64))
                body[:] = product
        inputs['inv_inertia'] = rotation @ inputs['inv_inertia'] @ rotation.T
        for field in ('velocity', 'omega'):
            inputs[field] = inputs[field] @ rotation.T
    inputs['xpos'] = inputs['xpos'] @ rotation.T + shift
    moved = _check(inputs)
    _close(moved.anchors, original.anchors @ rotation.T + shift)
    _close(moved.response, rotation @ original.response @ rotation.T)
    for field in ('error', 'relative_velocity', 'impulse', 'velocity', 'omega'):
        _close(getattr(moved, field), getattr(original, field) @ rotation.T)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_free_pair_conservation(dtype):
    inputs = _inputs(dtype)
    inputs['xquat'][:] = [0.5, 0.5, 0.5, 0.5]
    inputs['local_anchor'] = np.round(inputs['local_anchor'] * 8) / 8
    inputs['xpos'] = -inputs['local_anchor'][..., [2, 0, 1]]
    result = _check(inputs)
    np.testing.assert_array_equal(result.error, 0)

    def totals(velocity, omega):
        momentum = velocity / inputs['inv_mass'][..., None]
        spin = np.linalg.solve(inputs['inv_inertia'], omega[..., None])[..., 0]
        angular = spin + np.cross(inputs['xpos'], momentum)
        return np.concatenate((momentum.sum(axis=1), angular.sum(axis=1)), axis=1)

    _close(totals(result.velocity, result.omega), totals(inputs['velocity'], inputs['omega']))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_successive_updates(dtype):
    inputs = _inputs(dtype)
    for _ in range(6):
        result = _check(inputs)
        inputs['velocity'] = result.velocity
        inputs['omega'] = result.omega
        inputs['xpos'] += inputs['dt'][:, None, None] * result.velocity
        for pair, spins, tensors, step in zip(
            inputs['xquat'], result.omega, inputs['inv_inertia'], inputs['dt'], strict=True
        ):
            for body, spin, tensor in zip(pair, spins, tensors, strict=True):
                quat = body.astype(np.float64)
                mujoco.mju_quatIntegrate(quat, _rotation(quat).T @ spin, step)
                body[:] = quat
                frame = _rotation(body)
                tensor[:] = frame @ np.diag([0.4, 1.2, 2.1]) @ frame.T
