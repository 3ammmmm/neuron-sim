"""Independent dense rigid-body reference and analytic hinge motions, then the kernel against the reference.

The kernel cases run real NKI launches against closed forms and the dense reference, and compile the actual
hinge for trn2 to compare the BIR simulator outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_hinge.reference import HingeResult, run
from tests.support import compiled as compiled_support
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    return matrix.reshape(3, 3)


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _case(dtype, count=1, random=False):
    shape = (count, 2, 3)
    data = dict(xpos=np.zeros(shape), xquat=np.tile([1., 0., 0., 0.], (count, 2, 1)),
                local_anchor=np.zeros(shape), local_axis=np.tile([0., 0., 1.], (count, 2, 1)),
                velocity=np.zeros(shape), omega=np.zeros(shape), inv_mass=np.ones((count, 2)),
                inv_inertia=np.tile(np.eye(3), (count, 2, 1, 1)), beta=np.full(count, .1), dt=np.full(count, .2))
    if random:
        rng = np.random.default_rng(5062)
        quat = _unit(rng.normal(size=(count, 2, 4)))
        frames = np.array([[_rotation(body) for body in pair] for pair in quat])
        direction = _unit(rng.normal(size=(count, 1, 3)))
        axes = direction + rng.uniform(-.2, .2, shape)
        data.update(xquat=quat, local_axis=np.einsum('ebji,ebj->ebi', frames, axes),
                    local_anchor=rng.uniform(-.4, .4, shape), xpos=rng.uniform(-1, 1, shape),
                    omega=rng.uniform(-1, 1, shape), velocity=rng.uniform(-1, 1, shape),
                    inv_mass=rng.uniform(.6, 1.4, (count, 2)), beta=rng.uniform(0, .1, count),
                    dt=rng.uniform(.08, .2, count),
                    inv_inertia=frames @ np.diag([.6, 1., 1.5]) @ frames.swapaxes(-1, -2))
    return {name: value.astype(dtype) for name, value in data.items()} | {'valid': np.ones(count, bool)}


def _dense(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    frames = np.array([_rotation(body) for body in xquat])
    arms = np.einsum('bij,bj->bi', frames, local_anchor)
    anchors = xpos + arms
    unit = _unit(local_axis)
    axes = np.einsum('bij,bj->bi', frames, unit)
    seed = np.eye(3)[1 if abs(unit[0, 1]) < .5 else 2]
    second = _unit(np.cross(unit[0], seed))
    tangent = frames[0] @ np.column_stack((np.cross(second, unit[0]), second))
    error = np.r_[anchors[1] - anchors[0], tangent.T @ axes[1]]
    jac = np.zeros((5, 12))
    inverse = np.zeros((12, 12))
    for body, sign in enumerate((-1, 1)):
        start = 6 * body
        jac[:3, start:start + 3] = sign * np.eye(3)
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
        for index, spin in enumerate(np.eye(3)):
            column = start + 3 + index
            jac[:3, column] = sign * np.cross(spin, arms[body])
            if body == 0:
                jac[3:, column] = np.cross(spin, tangent.T) @ axes[1]
            else:
                jac[3:, column] = tangent.T @ np.cross(spin, axes[1])
    twist = np.column_stack((velocity, omega)).ravel()
    relative = jac @ twist
    response = jac @ inverse @ jac.T
    assert valid and axes[0] @ axes[1] > 0
    bias = beta * error / dt
    impulse = np.linalg.solve(response, -relative - bias)
    updated = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    return anchors, axes, error, relative, bias, response, impulse, updated[:, :3], updated[:, 3:]


def _check(data):
    before = {name: value.copy() for name, value in data.items()}
    reference = [_dense(**{name: value[index].astype(np.float64) for name, value in data.items()})
                 for index in range(len(data['valid']))]
    result = run(**data)
    assert result.no_response.dtype == np.bool_
    np.testing.assert_array_equal(result.no_response, np.zeros_like(data['valid']))
    for actual, expected in zip(result[:-1], zip(*reference, strict=True), strict=True):
        assert actual.dtype == data['xpos'].dtype
        _close(actual, np.array(expected))
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value)
    return result


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_projection(dtype, count):
    _check(_case(dtype, count, random=True))


@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    data = _case(dtype, 7, random=True)
    data['inv_mass'][:, fixed] = 0
    data['inv_inertia'][:, fixed] = 0
    result = _check(data)
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[:, fixed], data[name][:, fixed])


@pytest.mark.parametrize('offset', [0., 1.])
def test_reference_free_spin(dtype, offset):
    data = _case(dtype)
    data['local_anchor'][..., 0] = offset
    data['omega'][0, :, 2] = [-2, 3]
    data['velocity'][0, :, 1] = [2 * offset, -3 * offset]
    result = run(**data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])


def test_tilted_axis_spin(dtype):
    data = _case(dtype)
    data['local_axis'][0, 1] = [3, 0, 4]
    data['omega'][0, 1] = [6, 0, 8]
    result = run(**(data | {'beta': 0., 'dt': .1, 'valid': True}))
    assert not result.no_response[0]
    _close(result.impulse, np.zeros((1, 5)))
    _close(result.omega, data['omega'])


def test_chart_boundary(dtype):
    data = _case(dtype, 3)
    data['local_axis'][:, 1] = [[1, 0, np.sqrt(np.finfo(dtype).eps) / 2], [1, 0, -.5], [1, 0, .5]]
    result = run(**data)
    np.testing.assert_array_equal(result.no_response, [True, True, False])
    np.testing.assert_array_equal(result.impulse[:2], 0)
    _close(result.omega[2, :, 1], [.5, -.5])


def test_eccentric_torque(dtype):
    data = _case(dtype)
    data['inv_mass'][:, 0] = 0
    data['inv_inertia'][:, 0] = 0
    data['local_anchor'][0, 1, 0] = 1
    data['xpos'][0, 1, 0] = -1
    data['velocity'][0, 1, 1] = 1
    result = run(**data)
    _close(result.impulse, [[0., -.5, 0., 0., 0.]])
    _close(result.omega[0, 1], [0., 0., -.5])
    _close(result.velocity[0, 1], [0., .5, 0.])


@pytest.mark.parametrize('beta', [0., .2])
def test_static_tilt_and_gap(dtype, beta):
    data = _case(dtype)
    data['beta'].fill(beta)
    data['local_axis'][0, 1] = [3, 0, 4]
    data['xpos'][0, 1] = [1, -1, 2]
    result = _check(data)
    _close(result.error, [[1., -1., 2., 0., -.6]])
    _close(result.omega[0, :, 1], np.array([.375, -.375]) * beta / .2)


def test_mixed_inactive(dtype):
    data = _case(dtype, 9)
    data['velocity'][:, 0] = [1, 2, 3]
    data['omega'][:, 1] = [-1, 1, 2]
    data['local_axis'][1, 1] = [1, 0, 0]
    data['local_axis'][2, 1] = [0, 0, -1]
    data['local_axis'][3, 0] = 0
    data['inv_mass'][4:6] = 0
    data['inv_inertia'][4] = 0
    data['local_anchor'][5] = [[1, 2, 3], [1, 2, 3]]
    data['inv_inertia'][6, :, 0, 0] = 0
    data['valid'][7] = False
    data['dt'][7] = 0
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.no_response, [False] + [True] * 7 + [False])
    for field in (result.impulse, result.bias):
        np.testing.assert_array_equal(field[1:8], 0)
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[1:8], data[name][1:8])
    _close(result.impulse[[0, 8]], np.tile([.5, 1., 1.5, -.5, .5], (2, 1)))


def test_common_rotation(dtype):
    data = _case(dtype, 7, random=True)
    original = _check(data)
    rotations = _unit(np.random.default_rng(310).normal(size=(7, 4)))
    frames = np.array([_rotation(quat) for quat in rotations])
    for name in ('xpos', 'velocity', 'omega'):
        data[name] = (data[name] @ frames.swapaxes(-1, -2)).astype(dtype)
    data['inv_inertia'] = (frames[:, None] @ data['inv_inertia'] @ frames[:, None].swapaxes(-1, -2)).astype(dtype)
    for index, pair in enumerate(data['xquat']):
        for body in pair:
            product = np.empty(4)
            mujoco.mju_mulQuat(product, rotations[index], body.astype(np.float64))
            body[:] = product
    rotated = _check(data)
    for name in ('velocity', 'omega'):
        _close(getattr(rotated, name), getattr(original, name) @ frames.swapaxes(-1, -2))
    _close(rotated.impulse[:, 3:], original.impulse[:, 3:])
    _close(rotated.impulse[:, :3], np.einsum('eij,ej->ei', frames, original.impulse[:, :3]))


BOUND = 16 * np.finfo(np.float32).eps


def boundaries():
    data = _case(np.float32, 14)
    eps = np.finfo(np.float32).eps
    data['inv_inertia'][:3, :, 0, 0] = np.array([4, 5, 6])[:, None] * eps
    for index, scale in enumerate((4, 6), 3):
        small = scale * eps
        data['inv_inertia'][index, :, :2, :2] = np.array([[1+small, 1-small], [1-small, 1+small]]) / 2
    data['local_axis'][5:8, 0, 2] = [.99e-15, 1e-15, 1.01e-15]
    data['local_axis'][8:10, 1] = [[1, 0, np.sqrt(eps) / 2], [1, 0, -.5]]
    data['local_axis'][10, 1] = [1, 0, .5]
    data['inv_mass'][11] = 0
    data['local_anchor'][11] = [[1, 2, 3], [1, 2, 3]]
    data['valid'][12] = False
    data['dt'][12] = 0
    data['inv_mass'][13] = data['inv_inertia'][13] = 0
    data['velocity'][:, 0] = [1, 2, -3]
    return data


def mixed(count):
    data = _case(np.float32, count, random=True)
    if count == 1:
        return data
    for side in range(2):
        data['inv_mass'][side, side] = data['inv_inertia'][side, side] = 0
        data['velocity'][side, side, 0] = -0.
    data['valid'][2] = False
    data['dt'][2] = 0
    data['local_axis'][3, 1] = 0
    data['inv_mass'][4] = data['inv_inertia'][4] = 0
    data['local_axis'][5, 1] *= -1
    if count < 20:
        return data
    plain = _case(np.float32, 13)
    for name, value in plain.items():
        data[name][6:19] = value
    data['local_anchor'][6, :, 0] = 1
    data['omega'][6, :, 2] = [-2, 3]
    data['velocity'][6, :, 1] = [2, -3]
    data['inv_mass'][7, 0] = data['inv_inertia'][7, 0] = 0
    data['local_anchor'][7, 1, 0] = 1
    data['xpos'][7, 1, 0] = -1
    data['velocity'][7, 1, 1] = 1
    data['local_axis'][8, 1] = [3, 0, 4]
    data['xpos'][8, 1] = [1, -1, 2]
    data['inv_mass'][9] = 0
    data['local_anchor'][9] = [1, 2, 3]
    data['inv_inertia'][10:13, :, 0, 0] = np.array([0, 4, 6])[:, None] * np.finfo(np.float32).eps
    data['local_axis'][13, 0] = [0, 0, 1e-16]
    data['local_axis'][14, 1] = [1, 0, 0]
    data['local_axis'][15] = [0, 2, 0]
    data['velocity'][15, 0] = [1, -2, 3]
    data['local_axis'][16, 1] = [3, 0, 4]
    data['omega'][16, 1] = [6, 0, 8]
    data['beta'][16] = 0
    data['valid'][17:19] = False
    data['velocity'][17, 0, 1] = np.nan
    data['velocity'][18, 1, 0] = np.inf
    return data


def compare(data, kernel, batches):
    count = len(data['valid'])
    assert len(batches) == (count + 128 * kernel.G - 1) // (128 * kernel.G)
    assert kernel.writes == HingeResult._fields
    expected = run(**data)
    outputs = []
    worst = (0., '', ())
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        for part in parts:
            assert part.shape[:2] == (128, kernel.G)
            assert part.dtype == (np.int32 if name == 'no_response' else np.float32)
        actual = np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
        outputs.append(actual)
        if name == 'no_response':
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        assert target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(actual), finite)
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
        if name in ('bias', 'impulse'):
            np.testing.assert_array_equal(actual[expected.no_response], 0)
        if name in ('velocity', 'omega'):
            fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
            preserve = fixed | expected.no_response[:, None]
            assert actual[preserve].tobytes() == data[name][preserve].tobytes()
        reference = target[finite].astype(np.float64)
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = abs(actual[finite] - reference) / (1 + abs(reference))
        location = tuple(map(int, np.unravel_index(ratio.argmax(), target.shape)))
        worst = max(worst, (float(ratio.max()), name, location))
    value, field, location = worst
    assert value <= BOUND, worst
    return HingeResult(*outputs)


def simulate(data, group=1):
    from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    state = SimpleNamespace(nenv=len(data['valid']), **data)
    with _testing.simulator_only():
        kernel = maximal_hinge.build(G=group)
        batches = [kernel.simulate_batch(*args) for args in kernel.batches(state)]
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 21
    return compare(data, kernel, batches)


@pytest.mark.simulator
def test_boundaries():
    result = simulate(boundaries())
    np.testing.assert_array_equal(np.flatnonzero(result.no_response), [0, 1, 3, 5, 8, 9, 11, 12, 13])


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'group'), [(1, 1), (7, 1), (129, 1), (129, 2)])
def test_mixed(count, group):
    result = simulate(mixed(count), group)
    if count == 129:
        np.testing.assert_array_equal(np.flatnonzero(result.no_response), [2, 3, 4, 5, 9, 10, 11, 13, 14, 17, 18])
        np.testing.assert_array_equal(result.impulse[6], 0)
        assert result.omega[7, 1, 2] < 0


@pytest.mark.simulator
@pytest.mark.parametrize('fixed', [None, 0, 1])
def test_dense(fixed):
    data = _case(np.float32, 7, random=True)
    if fixed is not None:
        data['inv_mass'][:, fixed] = data['inv_inertia'][:, fixed] = 0
    result = simulate(data)
    assert not result.no_response.any()
    for env in range(7):
        reference = _dense(**{name: value[env].astype(np.float64) for name, value in data.items()})
        for actual, target in zip(result[:-1], reference, strict=True):
            assert np.max(abs(actual[env] - target) / (1 + abs(target))) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('offset', [0., 1., -.5])
def test_kernel_free_spin(offset):
    data = _case(np.float32)
    data['local_anchor'][0, :, 0] = offset
    data['omega'][0, :, 2] = [-2, 3]
    data['velocity'][0, :, 1] = [2 * offset, -3 * offset]
    result = simulate(data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])


@pytest.mark.simulator
@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('speed', [-1., 2.])
def test_eccentric(side, speed):
    data = _case(np.float32)
    data['inv_mass'][0, 1-side] = data['inv_inertia'][0, 1-side] = 0
    data['local_anchor'][0, side, 0] = 1
    data['xpos'][0, side, 0] = -1
    data['velocity'][0, side, 1] = speed
    result = simulate(data)
    for actual, target in ((result.omega[0, side, 2], -speed / 2), (result.velocity[0, side, 1], speed / 2)):
        assert abs(actual - target) / (1 + abs(target)) <= BOUND


@pytest.mark.simulator
@pytest.mark.parametrize('beta', [0., .2])
def test_static_tilt(beta):
    data = _case(np.float32)
    data['local_axis'][0, 1] = [3, 0, 4]
    data['xpos'][0, 1] = [1, -1, 2]
    data['beta'].fill(beta)
    result = simulate(data)
    target = np.array([.375, -.375]) * beta / .2
    assert np.max(abs(result.omega[0, :, 1] - target) / (1 + abs(target))) <= BOUND


@pytest.mark.simulator
def test_reversed_axis_derivative_is_detected(monkeypatch):
    from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge

    original = maximal_hinge._response

    def reversed_rows(cx, arm, angular, inertia, mass):
        for vector in angular:
            cx.issue('neg', vector, vector)
        return original(cx, arm, angular, inertia, mass)

    monkeypatch.setattr(maximal_hinge, '_response', reversed_rows)
    with pytest.raises(AssertionError, match='response|impulse|omega|velocity'):
        simulate(_case(np.float32, 7, random=True))


@pytest.fixture(scope='module')
def tools():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        yield compiled_support.namespace()


def compiled(data, tmp_path, tools):
    from neuron_sim.constraint.maximal.maximal_hinge import kernel as maximal_hinge

    kernel = maximal_hinge.build()
    state = SimpleNamespace(nenv=len(data['valid']), **data)
    batches = []
    for index, args in enumerate(kernel.batches(state)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        counts = tools['instruction_counts'](folder)
        assert counts['TENSOR_TENSOR'] and counts['ACTIVATE']
        assert len(outputs) == len(kernel.writes)
        batches.append(outputs)
    return compare(data, kernel, batches)


@pytest.mark.compiled
@pytest.mark.parametrize('count', [1, 7, 129])
def test_compiled(count, tmp_path, tools):
    compiled(mixed(count), tmp_path, tools)


@pytest.fixture(scope='module')
def boundary_result(tmp_path_factory, tools):
    return compiled(boundaries(), tmp_path_factory.mktemp('boundaries'), tools)


@pytest.mark.compiled
@pytest.mark.parametrize(('env', 'inactive'), [
    (0, True), (1, True), (2, False), (3, True), (4, False), (5, True), (6, False), (7, False),
    (8, True), (9, True), (10, False), (11, True), (12, True), (13, True),
], ids=['rank-below', 'rank-equal', 'rank-above', 'coupled-singular', 'coupled-active',
        'axis-short', 'axis-minimum', 'axis-long', 'chart-small', 'chart-negative', 'chart-positive',
        'dependent-moments', 'disabled-zero-dt', 'both-fixed'])
def test_compiled_boundary(boundary_result, env, inactive):
    assert boundary_result.no_response[env] == inactive
    if inactive:
        assert not boundary_result.impulse[env].any()
    else:
        assert boundary_result.impulse[env].any()
