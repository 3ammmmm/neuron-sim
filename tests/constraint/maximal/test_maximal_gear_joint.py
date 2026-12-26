"""Closed-form shafts and dense virtual-work checks for gear coupling.

Compare both NKI execution paths with the independent reference solver.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_gear_joint import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_gear_joint.reference import run
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_inputs(dtype, count=1):
    def tile(value):
        return np.broadcast_to(value, (count,) + np.shape(value)).astype(dtype)

    return dict(xpos=tile(np.zeros((4, 3))), xquat=tile([[1, 0, 0, 0]] * 4),
                local_anchor=tile(np.zeros((2, 2, 3))), velocity=tile(np.zeros((4, 3))),
                omega=tile(np.zeros((4, 3))), inv_inertia=tile([np.eye(3)] * 4), inv_mass=tile(np.ones(4)),
                body_id=np.array([[0, 1], [2, 3]]), local_axis=tile([[0, 0, 1]] * 2),
                hinge=np.ones((count, 2), bool), ratio=tile(2), reference=tile(0.25), beta=tile(0.25),
                dt=tile(0.125), valid=np.ones(count, bool))


def _reference_compare(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


def _multiply(left, right):
    product = np.empty(4)
    mujoco.mju_mulQuat(product, left, right)
    return product


def _reference(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, body_id, local_axis, hinge,
               ratio, reference, beta, dt, valid):
    size = 6 * len(xpos)
    inverse = np.zeros((size, size))
    rotation = np.empty((len(xpos), 3, 3))
    for index, quat in enumerate(xquat):
        offset = 6 * index
        inverse[offset:offset + 3, offset:offset + 3] = np.eye(3) * inv_mass[index]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = inv_inertia[index]
        mujoco.mju_quat2Mat(rotation[index].ravel(), quat)

    rows = np.empty((2, size))
    coordinate = np.empty(2)
    for joint, (base, tip) in enumerate(body_id):
        local = local_axis[joint]
        axis = rotation[base] @ local
        arms = rotation[[base, tip]] @ local_anchor[joint, :, :, None]
        start, end = arms[..., 0]
        gap = xpos[tip] + end - xpos[base] - start
        conjugate = xquat[base] * [1, -1, -1, -1]
        relative = _multiply(conjugate, xquat[tip])
        scalar, axial = relative[0], relative[1:] @ local
        angle = np.arctan2(2 * scalar * axial, scalar**2 - axial**2)
        coordinate[joint] = angle if hinge[joint] else gap @ axis
        for column, basis in enumerate(np.eye(size)):
            first, second = basis.reshape(-1, 6)[[base, tip]]
            if hinge[joint]:
                delta = np.r_[0., second[3:] - first[3:]] / 2
                derivative = _multiply(conjugate, _multiply(delta, xquat[tip]))
                rate = 2 * (scalar * (derivative[1:] @ local) - axial * derivative[0]) / (scalar**2 + axial**2)
            else:
                point0 = first[:3] + np.cross(first[3:], start)
                point1 = second[:3] + np.cross(second[3:], end)
                rate = axis @ (point1 - point0) + gap @ np.cross(first[3:], axis)
            rows[joint, column] = rate

    state = np.column_stack((velocity, omega)).ravel()
    weights = np.array([1., ratio])
    jacobian = weights @ rows
    error = weights @ coordinate - reference
    speed = jacobian @ state
    response = jacobian @ inverse @ jacobian
    committed = bool(valid and response > 0)
    mass = 1 / response if committed else 0.
    impulse = -(speed + beta * error / dt) / response if committed else 0.
    updated = (state + inverse @ (jacobian * impulse)).reshape(-1, 6)
    return coordinate, rows @ state, error, speed, mass, impulse, updated[:, :3], updated[:, 3:], committed


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('pair', [[2, 3], [1, 2], [2, 0], [1, 0]])
def test_dense_jacobian(dtype, count, pair):
    inputs = _reference_inputs(dtype, count)
    inputs['body_id'][1] = pair
    rng = np.random.default_rng(1212)
    for name in ('xpos', 'local_anchor', 'velocity', 'omega', 'ratio', 'reference'):
        inputs[name][:] = rng.uniform(-1, 1, inputs[name].shape)
    for name in ('xquat', 'local_axis'):
        value = rng.normal(size=inputs[name].shape)
        if name == 'xquat':
            value[..., 0] = 3
        inputs[name][:] = value / np.linalg.norm(value, axis=-1, keepdims=True)
    factor = rng.normal(size=inputs['inv_inertia'].shape) / 2
    inputs['inv_inertia'][:] = factor @ factor.swapaxes(-1, -2) + np.eye(3)
    inputs['inv_mass'][:] = rng.uniform(0.25, 2, (count, 4))
    inputs['hinge'][:] = np.array([[True, False], [False, True], [True, True], [False, False]])[np.arange(count) % 4]
    inputs['valid'][3::7] = False
    inputs['dt'][~inputs['valid']] = 0
    before = {name: value.copy() for name, value in inputs.items()}
    rows = [_reference(**{name: value if name == 'body_id' else value[index].astype(np.float64)
                          for name, value in inputs.items()}) for index in range(count)]
    with np.errstate(all='raise'):
        result = run(**inputs)
    for name, original in before.items():
        np.testing.assert_array_equal(inputs[name], original, strict=True)
    for actual, expected in zip(result, zip(*rows, strict=True), strict=True):
        if actual is result.committed:
            np.testing.assert_array_equal(actual, np.asarray(expected), strict=True)
        else:
            assert actual.dtype == dtype
            _reference_compare(actual, expected)


@pytest.mark.parametrize('ratio', [-3, -0.5, 0, 2])
@pytest.mark.parametrize('reference', [-0.75, 0.5])
def test_two_shafts(dtype, ratio, reference):
    inputs = _reference_inputs(dtype)
    inputs.update(ratio=ratio, reference=reference, hinge=True)
    inputs['inv_mass'][:] = 0
    inputs['inv_inertia'][0, [0, 2]] = 0
    inputs['inv_inertia'][0, 3, 2, 2] = 0.5
    angles = np.array([0.375, -0.625])
    inputs['xquat'][0, [1, 3], 0] = np.cos(angles / 2)
    inputs['xquat'][0, [1, 3], 3] = np.sin(angles / 2)
    inputs['xquat'][0, 3] *= -1
    inputs['omega'][0, :, 2] = [1, 3, 0, -1]
    result = run(**inputs)
    error = angles[0] + ratio * angles[1] - reference
    mass = 1 / (1 + ratio**2 / 2)
    impulse = -mass * (2 - ratio + 2 * error)
    assert result.committed.item()
    _reference_compare(result.coordinate, angles[None])
    _reference_compare(result.position_error, [error])
    _reference_compare(result.velocity_error, [2 - ratio])
    _reference_compare(result.effective_mass, [mass])
    _reference_compare(result.impulse, [impulse])
    _reference_compare(result.omega[0, :, 2], [1, 3 + impulse, 0, -1 + ratio * impulse / 2])
    inputs['omega'] = result.omega
    _reference_compare(run(**inputs).impulse, [0.])


@pytest.mark.parametrize('hinge', [True, False])
def test_shared_body_once(dtype, hinge):
    inputs = _reference_inputs(dtype, 5)
    inputs.update(hinge=hinge, body_id=[[0, 1], [1, 2]], reference=0.)
    inputs['ratio'][:] = [2, -1, 1, 2, 2]
    inputs['inv_inertia'][:, [0, 2]] = 0
    inputs['inv_mass'][:, [0, 2]] = 0
    inputs['valid'][3] = False
    inputs['dt'][3] = 0
    name = 'omega' if hinge else 'velocity'
    inputs[name][:4, 1, 2] = 3
    result = run(**inputs)
    np.testing.assert_array_equal(result.committed, [True, True, False, False, True])
    np.testing.assert_array_equal(result.effective_mass, [1, 0.25, 0, 0, 1])
    np.testing.assert_array_equal(result.impulse, [3, -1.5, 0, 0, 0])
    np.testing.assert_array_equal(getattr(result, name)[:, 1, 2], [0, 0, 3, 3, 0])


def test_prescribed_motion(dtype):
    inputs = _reference_inputs(dtype)
    inputs['inv_mass'][:] = 0
    inputs['inv_inertia'][:] = 0
    inputs['hinge'][0, 1] = False
    inputs['omega'][0, 1, 2] = 4
    inputs['velocity'][0, 2, 2] = 3
    result = run(**inputs)
    assert not result.committed.item()
    assert result.position_error.item() == -0.25
    assert result.velocity_error.item() == -2
    assert result.impulse.item() == result.effective_mass.item() == 0
    np.testing.assert_array_equal(result.velocity, inputs['velocity'])
    np.testing.assert_array_equal(result.omega, inputs['omega'])


def test_half_turn_and_undefined_twist(dtype):
    inputs = _reference_inputs(dtype, 4)
    inputs['xquat'][:2, 1] = [[0, 0, 0, 1], [0, 0, 0, -1]]
    inputs['xquat'][2:, 3] = [0, 1, 0, 0]
    inputs['ratio'][3] = 0
    with np.errstate(all='raise'):
        result = run(**inputs)
    _reference_compare(result.coordinate[:, 0], [np.pi, np.pi, 0, 0])
    np.testing.assert_array_equal(result.committed, [True, True, False, True])
    np.testing.assert_array_equal(result.omega[0], result.omega[1])
    np.testing.assert_array_equal(result.omega[2], inputs['omega'][2])
    assert result.impulse[3] == 0.25


CASES = ('positive', 'negative', 'zero', 'slide', 'hinge', 'mixed', 'shared', 'reversed', 'same',
         'fixed', 'disabled', 'singular', 'nonfinite', 'tail')


def _kernel_inputs(case, count=None):
    if count is None:
        count = {'positive': 1, 'tail': 129, 'mixed': 73, 'reversed': 37}.get(case, 7)
    rng = np.random.default_rng(112 + CASES.index(case))
    bodies = 4

    def random(*shape):
        return rng.uniform(-1, 1, (count, *shape)).astype(np.float32)

    def unit(value):
        return value / np.linalg.norm(value, axis=-1, keepdims=True)

    factor = random(bodies, 3, 3)
    quat = random(bodies, 4)
    quat[..., 0] += 2
    quat[::2, 1] *= -1
    inputs = dict(xpos=random(bodies, 3), xquat=unit(quat), local_anchor=random(2, 2, 3),
                  velocity=random(bodies, 3), omega=random(bodies, 3), inv_mass=1.25 + random(bodies),
                  inv_inertia=factor @ factor.swapaxes(-1, -2) + np.eye(3, dtype=np.float32),
                  body_id=[[0, 1], [2, 3]], local_axis=unit(random(2, 3)),
                  hinge=np.array([[True, False], [False, True], [True, True], [False, False]])[np.arange(count) % 4],
                  ratio=2 * random(), reference=random(), beta=.25, dt=np.full(count, .125, np.float32),
                  valid=np.ones(count, bool))
    if case in ('positive', 'negative', 'zero'):
        inputs.update(ratio={'positive': 2., 'negative': -3., 'zero': 0.}[case], hinge=True)
        inputs['inv_mass'][:] = 0
        inputs['inv_inertia'][:, [0, 2]] = 0
    elif case in ('slide', 'hinge'):
        inputs.update(hinge=case == 'hinge', body_id=[[0, 1], [1, 2]], reference=0., local_anchor=[0., 0., 0.],
                      local_axis=[0., 0., 1.], ratio=[2, -1, 1, 2, 2, 0, -2])
        inputs['xquat'][:] = [1, 0, 0, 0]
        for name in ('velocity', 'omega', 'xpos', 'inv_mass', 'inv_inertia'):
            inputs[name][:] = 0
        inputs['inv_mass'][:, 1] = 1
        inputs['inv_inertia'][:, 1] = np.eye(3)
        inputs['omega' if case == 'hinge' else 'velocity'][:4, 1, 2] = 3
        inputs['valid'][3] = False
    elif case in ('shared', 'reversed', 'same', 'tail'):
        inputs['body_id'][1] = {'shared': [0, 3], 'reversed': [1, 0], 'same': [0, 1], 'tail': [1, 2]}[case]
        inputs['valid'][3::7] = False
        inputs['dt'][~inputs['valid']] = 0
    elif case == 'fixed':
        inputs['inv_mass'][:] = 0
        inputs['inv_inertia'][:] = 0
    elif case == 'disabled':
        inputs.update(valid=False, dt=0.)
    elif case == 'singular':
        inputs.update(hinge=True, local_axis=[0, 0, 1])
        inputs['xquat'][:] = [1, 0, 0, 0]
        inputs['xquat'][:2, 1] = [[0, 0, 0, -1], [0, 0, 0, 1]]
        inputs['xquat'][2:4, 3] = [0, 1, 0, 0]
        inputs['ratio'][3] = 0
        inputs['xquat'][4, 1] = [0, 1, 0, 0]
    elif case == 'nonfinite':
        inputs['velocity'][1, 1, 1] = np.nan
        inputs['reference'][3] = np.inf
        inputs['reference'][5] = -np.inf
    return inputs


def _bad_env(result):
    return np.logical_or.reduce([~np.isfinite(value).reshape(len(value), -1).all(axis=1) for value in result[:-1]])


def _kernel_compare(actual, expected, inputs):
    np.testing.assert_array_equal(actual.committed, expected.committed, strict=True)
    worst = (0., '', ())
    np.testing.assert_array_equal(_bad_env(actual), _bad_env(expected))
    for name in expected._fields[:-1]:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        for category in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(category(got), category(ref))
        if name in ('velocity', 'omega'):
            fixed = inputs['inv_mass'] == 0 if name == 'velocity' else ~(inputs['inv_inertia'] != 0).any(axis=(2, 3))
            unchanged = fixed | ~expected.committed[:, None]
            np.testing.assert_array_equal(got[unchanged], ref[unchanged])
        if name in ('effective_mass', 'impulse'):
            np.testing.assert_array_equal(got[~expected.committed], ref[~expected.committed])
        finite = np.isfinite(ref)
        error = np.zeros_like(ref, dtype=np.float64)
        values = ref[finite].astype(np.float64)
        error[finite] = abs(got[finite] - values) / (1 + abs(values))
        index = tuple(map(int, np.unravel_index(error.argmax(), error.shape)))
        worst = max(worst, (float(error[index]), name, index))
    assert worst[0] <= 16 * np.finfo(np.float32).eps, worst


def _check(case, launch=None):
    from neuron_sim.constraint.maximal.maximal_gear_joint import kernel as gear

    inputs = _kernel_inputs(case)
    before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    flags = []

    def checked_launch(kernel, *args):
        outputs = kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
        assert np.isin(outputs[-2], [0., 1.]).all()
        flags.append(outputs[-1].ravel())
        return outputs

    with np.errstate(invalid='ignore'):
        expected = numpy_ref.run(**inputs)
        actual = gear.run(**inputs, launch=checked_launch)
    np.testing.assert_array_equal(np.concatenate(flags)[:len(expected.committed)], _bad_env(expected))
    for key, original in before.items():
        np.testing.assert_array_equal(inputs[key], original, strict=True)
    _kernel_compare(actual, expected, inputs)
    if case in ('slide', 'hinge'):
        np.testing.assert_array_equal(actual.committed[:5], [True, True, False, False, True])
        np.testing.assert_array_equal(actual.impulse[:5], [3, -1.5, 0, 0, 0])
    if case == 'singular':
        np.testing.assert_array_equal(actual.committed[:5], [True, True, False, True, False])


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_level1(case):
    _check(case)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_level2(case, tmp_path):
    compiler = compiled.fresh()
    batches = []

    def launch(kernel, *args):
        folder = tmp_path / str(len(batches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(neff)
        return outputs

    _check(case, launch)
    assert len(batches) == (2 if case == 'tail' else 1)
