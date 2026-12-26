"""Dense virtual-work and implicit spring reference for maximal distance links.

Run identical maximal-coordinate frames through NKI and compiled trn2 simulation.
"""

from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_distance.reference import run
from tests.constraint.core.test_efc_jac import compile_program
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, count=1, pairs=((0, 1),)):
    def batch(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    bodies = np.max(pairs) + 1
    rows = len(pairs)
    position = batch(np.zeros((bodies, 3)))
    position[..., 0] = np.arange(bodies)
    return dict(xpos=position, xquat=batch([[1, 0, 0, 0]] * bodies), velocity=np.zeros_like(position),
                omega=np.zeros_like(position), inv_mass=batch(np.ones(bodies)), inv_inertia=batch([np.eye(3)] * bodies),
                body_id=np.array(pairs), local_anchor=batch(np.zeros((rows, 2, 3))), dt=batch(0.5),
                target=batch(np.ones(rows)), target_speed=batch(np.zeros(rows)), compliance=batch(np.zeros(rows)),
                damping=batch(np.zeros(rows)), valid=np.ones((count, rows), bool))


def _reference(xpos, xquat, velocity, omega, inv_mass, inv_inertia, body_id, local_anchor,
               dt, target, target_speed, compliance, damping, valid, iterations):
    size = 6 * len(xpos)
    inverse = np.zeros((size, size))
    for body, tensor in enumerate(inv_inertia):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = tensor
    arm = np.empty_like(local_anchor)
    for row, pair in enumerate(body_id):
        for end, body in enumerate(pair):
            mujoco.mju_rotVecQuat(arm[row, end], local_anchor[row, end], xquat[body])
    anchors = xpos[body_id] + arm
    gap = np.diff(anchors, axis=1)[:, 0]
    distance = np.linalg.norm(gap, axis=1)
    axis = gap / np.where(distance == 0, 1, distance)[:, None]
    jac = np.zeros((len(body_id), size))
    for row, pair in enumerate(body_id):
        for end, body in enumerate(pair):
            point_map = np.column_stack((np.eye(3), np.cross(np.eye(3), arm[row, end]).T))
            jac[row, 6 * body:6 * body + 6] = (-1, 1)[end] * axis[row] @ point_map

    twist = np.column_stack((velocity, omega)).ravel()
    speed = jac @ twist
    response = jac @ inverse @ jac.T
    diag = response.diagonal()
    active = valid & (diag > 0) & (distance > 0)
    mass = np.divide(1, diag, out=np.zeros_like(diag), where=active)
    error = distance - target
    weight = dt * (dt + compliance * damping)
    matrix = np.diag(compliance) + weight[:, None] * response
    rhs = weight * (target_speed - speed) - dt * error
    matrix[~active] = np.eye(len(body_id))[~active]
    rhs[~active] = 0
    impulse = np.zeros_like(error)
    for _ in range(iterations):
        impulse = np.linalg.solve(np.tril(matrix), rhs - np.triu(matrix, 1) @ impulse)
    updated = (twist + inverse @ jac.T @ impulse).reshape(-1, 6)
    wrench = (jac * (impulse / dt)[:, None]).reshape(len(body_id), -1, 6)[np.arange(len(body_id))[:, None], body_id]
    position, orientation = xpos.copy(), xquat.copy()
    for body, state in enumerate(updated):
        if inv_mass[body] or inv_inertia[body].any():
            position[body] += dt * state[:3]
            conjugate = xquat[body] * [1, -1, -1, -1]
            mujoco.mju_quatIntegrate(conjugate, -state[3:], dt)
            orientation[body] = conjugate * [1, -1, -1, -1]
    return dict(arm=arm, anchors=anchors, axis=axis, distance=distance, error=error, relative_velocity=speed,
                effective_mass=mass, no_response=~active, impulse=impulse,
                force=wrench[..., :3], torque=wrench[..., 3:],
                velocity=updated[:, :3], omega=updated[:, 3:], xpos=position, xquat=orientation)


def _check(data, iterations=1):
    before = {name: value.copy() for name, value in data.items()}
    references = []
    for env in range(len(data['xpos'])):
        fields = {name: value[env].astype(float) for name, value in data.items() if name not in ('body_id', 'valid')}
        references.append(_reference(**fields, body_id=data['body_id'], valid=data['valid'][env],
                                     iterations=iterations))
    with np.errstate(all='raise'):
        result = run(**data, iterations=iterations)
    for name, value in before.items():
        np.testing.assert_array_equal(data[name], value, strict=True)
    dtype = data['xpos'].dtype
    peak = 0.
    for name in references[0]:
        actual = getattr(result, name)
        expected = np.stack([ref[name] for ref in references])
        if name == 'no_response':
            np.testing.assert_array_equal(actual, expected, strict=True)
            continue
        assert actual.shape == expected.shape and actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, ratio.max())
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-2, -1))
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        mask = fixed if name.startswith('x') else fixed | result.no_response.all(axis=1)[:, None]
        assert getattr(result, name)[mask].tobytes() == data[name][mask].tobytes()
    for field in (result.effective_mass, result.impulse, result.force, result.torque):
        inactive = field[result.no_response]
        assert inactive.tobytes() == np.zeros_like(inactive).tobytes()
    return result


def _random_graph(dtype, count):
    data = _inputs(dtype, count, ((0, 1), (1, 2), (2, 0)))
    rng = np.random.default_rng(1705)
    data['xpos'][:, 2] = [0.5, 1, 0]
    for name in ('xpos', 'velocity', 'omega', 'local_anchor', 'target_speed'):
        data[name] += rng.uniform(-0.2, 0.2, data[name].shape)
    quat = rng.normal(size=data['xquat'].shape)
    data['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    factor = rng.uniform(-0.5, 0.5, data['inv_inertia'].shape)
    data['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    for name in ('inv_mass', 'target', 'damping', 'compliance', 'dt'):
        data[name][:] = rng.uniform(0.4, 1.2, data[name].shape)
    return data


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 4])
def test_dense_shared_graph(dtype, count, iterations):
    data = _random_graph(dtype, count)
    data['valid'][1::3, 1] = False
    _check(data, iterations)


def test_eccentric_angular_response(dtype):
    data = _inputs(dtype)
    data['local_anchor'][..., 1] = 1
    data['omega'][0, 0, 2] = 2
    result = _check(data)
    assert result.effective_mass.item() == 0.25 and result.impulse.item() == -0.5
    np.testing.assert_array_equal(result.omega[0, :, 2], [1.5, 0.5])
    np.testing.assert_array_equal(result.torque[0, 0, :, 2], [-1, 1])


@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    data = _random_graph(dtype, 7)
    data['inv_mass'][:, fixed] = 0
    data['inv_inertia'][:, fixed] = 0
    data['velocity'][:, fixed, 2] = -0.
    result = _check(data)
    assert result.force[:, 0, fixed].any()


def test_mixed_degenerate(dtype):
    data = _inputs(dtype, 7)
    data['velocity'][:, 1, 0] = 1
    data['compliance'][:] = 0.25
    data['local_anchor'][0, 0, 0, 0] = 1
    data['inv_mass'][1:4] = 0
    data['inv_inertia'][1] = 0
    data['local_anchor'][3, 0, 1, 1] = 1
    data['valid'][4] = False
    data['target_speed'][5] = 1
    result = _check(data)
    np.testing.assert_array_equal(result.no_response[:, 0], [True, True, True, False, True, False, False])
    assert not result.axis[0].any() and result.impulse[5, 0] == 0
    assert result.xpos[0, 1, 0] == 1.5


@pytest.mark.parametrize('damping', [0, 2])
def test_moving_target(dtype, damping):
    data = _inputs(dtype, 3)
    data['target'][:, 0] = [0.75, 1, 1.25]
    data['target_speed'][:, 0] = [-1, 0, 1]
    data['compliance'][:] = 0.25
    data['damping'][:] = damping
    result = _check(data)
    assert result.impulse[0, 0] < 0 == result.impulse[1, 0] < result.impulse[2, 0]
    data['xpos'], data['xquat'] = result.xpos, result.xquat
    data['velocity'], data['omega'] = result.velocity, result.omega
    data['target'] += data['dt'][:, None] * data['target_speed']
    _check(data)


def test_rigid_unequal_masses(dtype):
    data = _inputs(dtype, 2)
    data['inv_mass'][:] = [0.25, 0.75]
    data['target'][:, 0] = [0.5, 1.5]
    result = _check(data)
    np.testing.assert_array_equal(result.impulse[:, 0], [-1, 1])
    np.testing.assert_array_equal(result.velocity[..., 0], [[0.25, -0.75], [-0.25, 0.75]])
    np.testing.assert_array_equal(result.xpos[:, 1, 0] - result.xpos[:, 0, 0], data['target'][:, 0])


def test_shared_body_reads_previous_impulse(dtype):
    data = _inputs(dtype, pairs=((0, 1), (1, 2)))
    data['velocity'][0, 0, 0] = 2
    result = _check(data)
    np.testing.assert_array_equal(result.impulse[0], [1, 0.5])
    np.testing.assert_array_equal(result.velocity[0, :, 0], [1, 0.5, 0.5])


def test_global_rigid_transform(dtype):
    data = _random_graph(dtype, 7)
    original = _check(data)
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    for name in ('xpos', 'velocity', 'omega'):
        data[name] = data[name] @ rotation.T
    data['xpos'] += [0.25, -0.5, 0.125]
    data['inv_inertia'] = rotation @ data['inv_inertia'] @ rotation.T
    for index in np.ndindex(data['xquat'].shape[:-1]):
        rotated = np.empty(4)
        mujoco.mju_mulQuat(rotated, np.full(4, 0.5), data['xquat'][index].astype(float))
        data['xquat'][index] = rotated
    transformed = _check(data)
    for name in ('impulse', 'distance', 'axis', 'force', 'torque', 'velocity', 'omega'):
        expected = getattr(original, name).astype(float)
        if expected.ndim > 2:
            expected = expected @ rotation.T
        ratio = np.abs(getattr(transformed, name) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert ratio.max() <= 1, name


def _frame(case):
    if case == 'chain':
        data = _inputs(np.float32, pairs=((0, 1), (1, 2)))
        data['velocity'][0, 0, 0] = 2
    elif case == 'eccentric':
        data = _inputs(np.float32)
        data['local_anchor'][..., 1] = 1
        data['omega'][0, 0, 2] = 2
    elif case == 'unequal':
        data = _inputs(np.float32, 2)
        data['inv_mass'][:] = [.25, .75]
        data['target'][:, 0] = [.5, 1.5]
    elif case == 'mixed':
        data = _inputs(np.float32, 7)
        data['velocity'][:, 1, 0] = 1
        data['local_anchor'][0, 0, 0, 0] = 1
        data['inv_mass'][1:4] = 0
        data['inv_inertia'][1] = 0
        data['local_anchor'][3, 0, 1, 1] = 1
        data['valid'][4] = False
        data['target_speed'][5] = 1
    elif case == 'moving':
        data = _inputs(np.float32, 3)
        data['target'][:, 0] = [.75, 1, 1.25]
        data['target_speed'][:, 0] = [-1, 0, 1]
        data['compliance'][:] = .25
        data['damping'][:, 0] = [0, 1, 2]
    else:
        data = _random_graph(np.float32, 129 if case == 'tail' else 7)
        data['valid'][1::3, 1] = False
        if case == 'prescribed':
            data['inv_mass'][:, 0] = 0
            data['inv_inertia'][:, 0] = 0
            data['velocity'][:, 0, 2] = -0.
        if case == 'tail':
            data['valid'][-1] = [False, True, True]
    return data


def _compare(outputs, expected, data):
    inactive = expected.no_response
    fixed = (data['inv_mass'] == 0) & ~data['inv_inertia'].any(axis=(-2, -1))
    peak = absolute = 0.
    for name, actual, reference in zip(expected._fields, outputs, expected, strict=True):
        if name == 'no_response':
            np.testing.assert_array_equal(actual, reference.astype(np.int32), strict=True)
            continue
        assert actual.dtype == reference.dtype == np.float32
        assert np.isfinite(actual).all()
        if name in ('effective_mass', 'impulse', 'force', 'torque'):
            assert actual[inactive].tobytes() == reference[inactive].tobytes(), name
        if name in ('velocity', 'omega', 'xpos', 'xquat'):
            mask = fixed if name.startswith('x') else fixed | inactive.all(axis=1)[:, None]
            assert actual[mask].tobytes() == data[name][mask].tobytes(), name
        diff = abs(actual.astype(float) - reference)
        ratio = diff / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, ratio.max())
        absolute = max(absolute, diff.max())


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'trn2'])
@pytest.mark.parametrize('case, iterations', [('eccentric', 1), ('unequal', 1), ('mixed', 1), ('moving', 1),
                                              ('chain', 1), ('prescribed', 2), ('free', 0), ('tail', 4)])
def test_distance(level, case, iterations, tmp_path):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_distance import kernel as maximal_distance
    from neuron_sim.runtime import conv as _conv

    data = _frame(case)
    expected = _check(data, iterations)
    count, bodies = data['inv_mass'].shape
    kernel = maximal_distance.build(body_id=data['body_id'], nbody=bodies, iterations=iterations)
    assert kernel.writes == expected._fields
    assert kernel.sbuf_peak <= _conv.CAPACITY
    batches = []
    with patch('neuron_sim.constraint.maximal.maximal_distance.reference.run',
               side_effect=AssertionError('unexpected reference call')):
        for batch, args in enumerate(kernel.batches(SimpleNamespace(nenv=count, **data))):
            if level == 'nki':
                with np.errstate(divide='raise', invalid='raise'):
                    outputs = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(batch)
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    outputs, seconds, counts = compile_program(kernel, args, folder)
                assert counts['TENSOR_TENSOR'] > 0
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                assert report['instructions']['DMA'] == kernel.instructions['DMA']
            for output, reference in zip(outputs, expected, strict=True):
                assert output.shape[:2] == (128, kernel.G)
                assert output.size == 128 * kernel.G * reference[0].size
            batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    fields = [np.concatenate(parts).reshape(-1, *ref.shape[1:])[:count]
              for parts, ref in zip(zip(*batches, strict=True), expected, strict=True)]
    _compare(fields, expected, data)
