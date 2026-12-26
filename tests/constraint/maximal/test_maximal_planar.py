"""Dense Jacobian reference and planar joint null-space checks.

Float32 planar projection on NKI and the trn2 compiler simulator.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_planar.reference import run
from tests.support import compiled


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _case(dtype, count=1, random=False):
    shape = (count, 2, 3)
    data = dict(xpos=np.zeros(shape), xquat=np.tile([1., 0., 0., 0.], (count, 2, 1)),
                local_anchor=np.zeros(shape), local_frame=np.tile(np.eye(3)[:2], (count, 2, 1, 1)),
                velocity=np.zeros(shape), omega=np.zeros(shape), inv_mass=np.ones((count, 2)),
                inv_inertia=np.tile(np.eye(3), (count, 2, 1, 1)), beta=np.full(count, .1), dt=np.full(count, .2))
    if random:
        rng = np.random.default_rng(18043)
        quat = rng.normal(size=(count, 2, 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        rotations = np.array([[_rotation(body) for body in pair] for pair in quat])
        basis, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
        directions = basis[:, None, :2] + rng.uniform(-.15, .15, (count, 2, 2, 3))
        directions *= rng.uniform(.4, 2, (count, 2, 2, 1))
        data.update(xquat=quat, local_frame=directions @ rotations, local_anchor=rng.uniform(-.4, .4, shape),
                    xpos=rng.uniform(-.7, .7, shape), velocity=rng.uniform(-1, 1, shape),
                    omega=rng.uniform(-1, 1, shape), inv_mass=rng.uniform(.6, 1.5, (count, 2)),
                    inv_inertia=rotations @ np.diag([.5, .9, 1.4]) @ rotations.swapaxes(-1, -2),
                    beta=rng.uniform(0, .1, count), dt=rng.uniform(.08, .2, count))
    return {key: value.astype(dtype) for key, value in data.items()} | {'valid': np.ones(count, bool)}


def _skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def _dense(xpos, xquat, local_anchor, local_frame, velocity, omega, inv_mass, inv_inertia, beta, dt, valid):
    assert valid
    arms = np.empty((2, 3))
    frame = np.empty((2, 3, 3))
    inverse = np.zeros((12, 12))
    for body in range(2):
        rotation = _rotation(xquat[body])
        arms[body] = rotation @ local_anchor[body]
        first, second = local_frame[body] @ rotation.T
        first /= np.linalg.norm(first)
        second -= first * (first @ second)
        second /= np.linalg.norm(second)
        frame[body] = first, second, np.cross(first, second)
        offset = 6 * body
        inverse[offset:offset + 3, offset:offset + 3] = np.eye(3) * inv_mass[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[body]
    anchors = xpos + arms
    gap = anchors[1] - anchors[0]
    normal, other = frame[:, 2]
    error = np.r_[normal @ gap, frame[0, :2] @ other]
    jac = np.zeros((3, 12))
    jac[0, :3] = -normal
    jac[0, 6:9] = normal
    jac[0, 3:6] = normal @ _skew(arms[0]) - gap @ _skew(normal)
    jac[0, 9:] = -normal @ _skew(arms[1])
    for row, tangent in enumerate(frame[0, :2], 1):
        jac[row, 3:6] = -other @ _skew(tangent)
        jac[row, 9:] = -tangent @ _skew(other)
    twist = np.column_stack((velocity, omega)).ravel()
    rates = jac @ twist
    bias = beta * error / dt
    response = jac @ inverse @ jac.T
    impulse = np.linalg.solve(response, -rates - bias)
    updated = (twist + inverse @ jac.T @ impulse).reshape(2, 6)
    return anchors, frame, error, rates, bias, response, impulse, updated[:, :3], updated[:, 3:]


def _reference_check(data):
    before = {key: value.copy() for key, value in data.items()}
    reference = [_dense(**{key: value[index].astype(np.float64) for key, value in data.items()})
                 for index in range(len(data['valid']))]
    result = run(**data)
    np.testing.assert_array_equal(result.no_response, np.zeros_like(data['valid']), strict=True)
    dtype = data['xpos'].dtype
    limit = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12
    for name, actual, values in zip(result._fields[:-1], result[:-1], zip(*reference, strict=True), strict=True):
        expected = np.array(values)
        assert actual.dtype == dtype and actual.shape == expected.shape
        ratio = np.max(np.abs(actual - expected) / ((1 + np.abs(expected)) * limit))
        assert ratio <= 1, (name, ratio)
    for key, value in before.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_projection(dtype, count):
    _reference_check(_case(dtype, count, random=True))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_end(dtype, fixed):
    data = _case(dtype, 7, random=True)
    data['inv_mass'][:, fixed] = 0
    data['inv_inertia'][:, fixed] = 0
    result = _reference_check(data)
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[:, fixed].tobytes() == data[name][:, fixed].tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('motion', ['first', 'second', 'spin', 'rest'])
def test_free_motion(dtype, motion):
    data = _case(dtype)
    data['local_frame'][:] = [[0, 2, 0], [0, 1, 3]]
    data['local_frame'][:, 1] = [[0, 0, 1], [0, -1, 0]]
    data['xpos'][:, 1] = [0, 2, -3]
    data['local_anchor'][:, 1] = [0, 1, 1]
    if motion == 'spin':
        data['omega'][:, 1, 0] = -3
    elif motion != 'rest':
        data['velocity'][:, 1, 1 if motion == 'first' else 2] = 4
    result = _reference_check(data)
    for field in (result.error, result.row_velocity, result.impulse):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.omega, data['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_corotating_gap(dtype):
    data = _case(dtype)
    data['xpos'][:, 1, 0] = 2
    data['omega'][:, :, 1] = 3
    data['velocity'][:, 1, 2] = -6
    result = _reference_check(data)
    np.testing.assert_array_equal(result.impulse, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_eccentric_coupling(dtype):
    data = _case(dtype)
    data['local_anchor'][:, 1] = [1, -2, 0]
    data['xpos'][:, 1] = [-1, 2, 1]
    data['velocity'][:, 1, 2] = 2
    result = _reference_check(data)
    assert np.all(result.response[0, 0, 1:] != 0)
    assert np.all(result.impulse != 0)
    assert np.all(result.omega[:, :, :2] != 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_no_response(dtype):
    data = _case(dtype, 9)
    data['velocity'][:, 1, 2] = 2
    data['omega'][:, 0] = [-0., 1, 2]
    data['xpos'][:, 1, 2] = 1
    data['valid'][0] = False
    data['dt'][0] = 0
    data['local_frame'][1, 0, 0] = 0
    data['local_frame'][2, 1, 1] = [2, 0, 0]
    data['local_frame'][3, 1, 1] = [0, -1, 0]
    data['local_frame'][4, 1, 1] = [0, 0, 1]
    data['inv_mass'][5:7] = 0
    data['inv_inertia'][5] = 0
    data['inv_inertia'][7, :, 0, 0] = 0
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.no_response, np.arange(9) < 8, strict=True)
    for field in result[:-1]:
        assert np.isfinite(field).all()
    for field in (result.bias, result.impulse):
        np.testing.assert_array_equal(field[:8], 0)
    for name in ('velocity', 'omega'):
        assert getattr(result, name)[:8].tobytes() == data[name][:8].tobytes()
    np.testing.assert_array_equal(result.frame[[1, 2], [0, 1]], 0)
    np.testing.assert_array_equal(np.linalg.matrix_rank(result.response[5:8]), [0, 2, 2])
    assert np.any(result.impulse[8])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_dependent_rows(dtype):
    data = _case(dtype)
    data['inv_mass'][:] = 0
    data['inv_inertia'][:, 0] = 0
    data['local_anchor'][:, 1] = [1, 2, 0]
    data['omega'][:, 1] = [1, 2, 3]
    result = run(**data)
    assert np.all(result.response[0].diagonal() > 0)
    assert np.linalg.matrix_rank(result.response[0]) == 2
    assert result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['dt', 'valid', 'omega'])
def test_invalid_input(dtype, field):
    data = _case(dtype)
    data[field] = 0 if field != 'omega' else data[field].astype(np.int32)
    with pytest.raises(ValueError):
        run(**data)


CASES = ('eccentric', 'tangent_x', 'tangent_y', 'spin', 'corotating', 'fixed_first', 'fixed_second',
         'tilted', 'anisotropic', 'dependent', 'degenerate', 'opposed', 'disabled', 'spectrum', 'random', 'tail')


def _inputs(case):
    from neuron_sim.constraint.maximal.maximal_planar import kernel as maximal_planar

    count = {'random': 7, 'tail': 129, 'degenerate': 4, 'spectrum': 5}.get(case, 1)
    shape = (count, 2, 3)
    frame = np.tile(np.eye(3)[:2], (count, 2, 1, 1))
    quat = np.tile([1., 0., 0., 0.], (count, 2, 1))
    xpos, anchor, velocity, omega = (np.zeros(shape) for _ in range(4))
    inertia = np.tile(np.eye(3), (count, 2, 1, 1))
    mass = np.ones((count, 2))
    valid = np.ones(count, bool)
    beta, dt = np.full(count, .1), np.full(count, .2)
    velocity[:, 1, 2] = 1.25
    if case == 'eccentric':
        anchor[:, 1] = [1, -2, 0]
        xpos[:, 1] = [-1, 2, .5]
    elif case in ('tangent_x', 'tangent_y', 'spin'):
        velocity[:] = 0
        xpos[:, 1] = [2, -3, 0]
        if case == 'spin':
            omega[:, 1, 2] = -4
        else:
            velocity[:, 1, int(case == 'tangent_y')] = 3
    elif case == 'corotating':
        xpos[:, 1, 0] = 2
        omega[:, :, 1] = 3
        velocity[:, 1, 2] = -6
    elif case.startswith('fixed'):
        end = int(case == 'fixed_second')
        mass[:, end] = 0
        inertia[:, end] = 0
        omega[:, end] = [-0., .25, -.5]
        velocity[:, end, 0] = -0.
        anchor[:, 0] = [.25, .5, -.25]
    elif case == 'tilted':
        frame[:, 0] = [[0, 2, 0], [0, 1, 3]]
        frame[:, 1] = [[.25, 1, 0], [-.125, .2, 1]]
        xpos[:, 1] = [.5, -.1, .2]
    elif case == 'anisotropic':
        inertia[:, 0] = [[1, .4, .2], [.4, 2, -.1], [.2, -.1, .75]]
        omega[:, 0] = [.75, -.5, .25]
        anchor[:, 1] = [.2, .3, .4]
    elif case == 'dependent':
        mass[:] = 0
        inertia[:, 0] = 0
        anchor[:, 1] = [1, 2, 0]
        omega[:, 1] = [1, 2, 3]
    elif case == 'degenerate':
        frame[0, 0, 0] = 0
        frame[1, 1, 1] = [2, 0, 0]
        frame[2, 0, 1] = [1, 1e-5, 0]
        frame[3, 1, 1] = [0, 0, 1]
    elif case == 'opposed':
        frame[:, 1, 1, 1] = -1
    elif case == 'disabled':
        valid[:] = False
        dt[:] = 0
        omega[:, 0] = [-0., 2, 3]
    elif case == 'spectrum':
        mass[:4] = 0
        inertia[0] = 0
        inertia[2, :, 0, 0] = 0
        mass[3] = 2.**-22
        mass[4] = 2.**-10
    else:
        rng = np.random.default_rng(118 + count)
        for array in (xpos, anchor, velocity, omega):
            array[:] = rng.uniform(-.4, .4, array.shape)
        quat[:, :, 1:] = rng.uniform(-.16, .16, (count, 2, 3))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        frame += rng.uniform(-.1, .1, frame.shape)
        factor = rng.uniform(-.3, .3, inertia.shape)
        inertia += factor @ factor.swapaxes(-1, -2)
        mass[:] = rng.uniform(.5, 1.5, mass.shape)
        beta[:] = rng.uniform(0, .15, count)
        dt[:] = rng.uniform(.1, .3, count)
        if case == 'tail':
            valid[::11] = False
            dt[~valid] = 0
            frame[127, 0] = 0
            inertia[19] = 0
            omega[128, 1] = [.8, -.25, .5]
    values = (xpos, quat, anchor, frame, velocity, omega, inertia, mass, beta, dt)
    if case == 'tail':
        for field in (*values, valid):
            field[1] = field[128]
    return dict(zip(maximal_planar.BINDING.reads, [value.astype(np.float32) for value in values] + [valid],
                    strict=True))


def _kernel_check(case, inputs, batches):
    reference = run(**inputs)
    count = len(inputs['valid'])
    actual = {}
    assert len(batches) == (count + 127) // 128
    for name, expected, parts in zip(reference._fields, reference, zip(*batches, strict=True), strict=True):
        result = np.concatenate(parts)[:count].reshape(expected.shape)
        actual[name] = result
        if name == 'no_response':
            np.testing.assert_array_equal(result, expected.astype(np.int32), strict=True)
            continue
        assert result.dtype == expected.dtype == np.float32
        assert np.isfinite(result).all()
        target = expected.astype(np.float64)
        ratio = np.abs(result - target) / ((np.abs(target) + 1) * (16 * np.finfo(np.float32).eps))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], expected[worst])
    stopped = reference.no_response
    for name, fixed in [('velocity', inputs['inv_mass'] == 0), ('omega', ~inputs['inv_inertia'].any(axis=(2, 3)))]:
        mask = stopped[:, None] | fixed
        assert actual[name][mask].tobytes() == inputs[name][mask].tobytes()
    for name in ('bias', 'impulse'):
        np.testing.assert_array_equal(actual[name][stopped], 0)
        assert actual[name][stopped].tobytes() == getattr(reference, name)[stopped].tobytes()
    if case in ('tangent_x', 'tangent_y', 'spin', 'corotating'):
        assert not stopped.any()
        np.testing.assert_array_equal(actual['impulse'], 0)
        for name in ('velocity', 'omega'):
            np.testing.assert_array_equal(actual[name], inputs[name])
    if case == 'eccentric':
        assert actual['response'][0, 0, 1:].all() and actual['impulse'].all()
    if case == 'dependent':
        assert actual['response'][0].diagonal().min() > 0 and stopped.all()
    if case == 'spectrum':
        np.testing.assert_array_equal(stopped, [True, True, True, True, False])
    if case == 'tail':
        assert stopped[0] and stopped[19] and stopped[127] and not stopped[128]
        for result in actual.values():
            assert result[1].tobytes() == result[128].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.constraint.maximal.maximal_planar import kernel as maximal_planar
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _inputs(case)
    data = SimpleNamespace(nenv=len(inputs['valid']), **inputs)
    with simulator_only():
        kernel = maximal_planar.build()
        batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    _kernel_check(case, inputs, batches)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path, monkeypatch):
    from neuron_sim.constraint.maximal.maximal_planar import kernel as maximal_planar

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compile_trn2 = compiled.namespace()['compile_trn2']
    inputs = _inputs(case)
    data = SimpleNamespace(nenv=len(inputs['valid']), **inputs)
    kernel = maximal_planar.build()
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and len(outputs) == 10
        assert (folder / 'sg00' / 'instruction_stats.txt').stat().st_size > 0
        batches.append(outputs)
    _kernel_check(case, inputs, batches)
