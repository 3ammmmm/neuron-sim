"""Body-frame Euler equations and analytic checks for world-frame free motion, then the kernel against the reference.

The kernel cases exercise the same world-frame step on NKI and trn2 compiler simulations.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_free_motion.reference import FreeMotionResult, run
from tests.support import compiled
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _inputs(dtype, nenv=7, nbody=4):
    rng = np.random.default_rng(9031)
    batch = (nenv, nbody)
    quat = rng.normal(size=batch + (4,))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    basis, _ = np.linalg.qr(rng.normal(size=batch + (3, 3)))
    moments = rng.uniform(1, 1.9, batch + (3,))
    arrays = {name: rng.normal(size=batch + (3,)) for name in ('xpos', 'velocity', 'omega', 'force', 'torque')}
    arrays.update(xquat=quat, mass=rng.uniform(0.25, 4, batch), inertia=(basis * moments[..., None, :])
                  @ basis.swapaxes(-1, -2), gravity=rng.normal(size=(nenv, 3)), dt=rng.uniform(0.01, 0.1, nenv))
    return {name: value.astype(dtype) for name, value in arrays.items()}


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(np.float64))
    return matrix.reshape(3, 3)


def _reference(xpos, xquat, velocity, omega, mass, inertia, force, torque, gravity, dt):
    rotation = _rotation(xquat)
    local = rotation.T @ omega
    rhs = rotation.T @ torque - np.cross(local, inertia @ local)
    local += dt * np.linalg.solve(inertia, rhs)
    linear = velocity + dt * (force / mass + gravity)
    orientation = xquat.copy()
    mujoco.mju_quatIntegrate(orientation, local, dt)
    world = rotation @ inertia @ rotation.T
    return world, np.linalg.inv(world), 1 / mass, linear, rotation @ local, xpos + dt * linear, orientation


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


@pytest.mark.parametrize('nenv,nbody', [(1, 1), (7, 3), (129, 4)])
def test_body_frame_reference(dtype, nenv, nbody):
    inputs = _inputs(dtype, nenv, nbody)
    before = {name: value.copy() for name, value in inputs.items()}
    result = run(**inputs)
    for name, value in before.items():
        np.testing.assert_array_equal(inputs[name], value)
    rows = []
    for env, body in np.ndindex(nenv, nbody):
        args = {name: value[env if name in ('gravity', 'dt') else (env, body)].astype(np.float64)
                for name, value in inputs.items()}
        rows.append(_reference(**args))
    for actual, expected in zip(result, zip(*rows, strict=True), strict=True):
        assert actual.dtype == dtype
        expected = np.asarray(expected)
        _close(actual, expected.reshape((nenv, nbody) + expected.shape[1:]))


def _rest(dtype):
    inputs = _inputs(dtype, 1, 1)
    for name in ('xpos', 'velocity', 'omega', 'force', 'torque', 'gravity'):
        inputs[name].fill(0)
    inputs.update(inertia=np.diag([2, 3, 4]).astype(dtype), dt=0.125)
    inputs['xquat'][:] = [1, 0, 0, 0]
    return inputs


def test_free_fall(dtype):
    inputs = _inputs(dtype)
    for name in ('omega', 'force', 'torque'):
        inputs[name].fill(0)
    inputs.update(gravity=[0, 0, -9.81], dt=0.02, mass=inputs['mass'][0], inertia=inputs['inertia'][0])
    result = run(**inputs)
    expected = inputs['velocity'] + np.array([0, 0, -9.81]) * 0.02
    _close(result.velocity, expected)
    _close(result.xpos, inputs['xpos'] + 0.02 * expected)
    _close(result.xquat, inputs['xquat'])
    np.testing.assert_array_equal(result.omega, 0)


@pytest.mark.parametrize('axis', range(3))
def test_pure_torque(dtype, axis):
    inputs = _rest(dtype)
    inputs['torque'][..., axis] = -12
    result = run(**inputs)
    speed = -12 * inputs['dt'] / (2 + axis)
    half = speed * inputs['dt'] / 2
    direction = np.eye(3)[axis]
    _close(result.omega[0, 0], speed * direction)
    _close(result.xquat[0, 0], np.r_[np.cos(half), np.sin(half) * direction])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.xpos, 0)


def test_gyroscopic_acceleration(dtype):
    inputs = _rest(dtype)
    inputs['omega'][:] = [2, 3, 4]
    result = run(**inputs)
    _close(result.omega[0, 0], np.array([2, 3, 4]) + inputs['dt'] * np.array([-6, 16 / 3, -1.5]))


@pytest.mark.parametrize('axis', range(3))
def test_principal_spin(dtype, axis):
    inputs = _rest(dtype)
    inputs['xquat'][:] = [0.5, -0.5, 0.5, 0.5]
    initial = inputs['xquat'][0, 0].astype(np.float64)
    local = 2 * np.eye(3)[axis]
    spin = _rotation(initial) @ local
    inputs['omega'][:] = spin
    for step in range(1, 9):
        result = run(**inputs)
        expected = initial.copy()
        mujoco.mju_quatIntegrate(expected, local, step * inputs['dt'])
        _close(result.xquat[0, 0], expected)
        _close(result.omega[0, 0], spin)
        rotation = _rotation(inputs['xquat'][0, 0])
        _close(result.inertia[0, 0], rotation @ inputs['inertia'] @ rotation.T)
        inputs.update(xquat=result.xquat, omega=result.omega)


@pytest.mark.parametrize('kind', ['fixed', 'kinematic', 'massless'])
def test_prescribed_state(dtype, kind):
    inputs = _inputs(dtype)
    mask = np.indices(inputs['mass'].shape).sum(axis=0) % 2 == 0
    baseline = run(**inputs)
    if kind == 'massless':
        inputs['mass'][mask] = 0
        inputs['inertia'][mask] = 0
    else:
        inputs[kind] = mask
    with np.errstate(all='raise'):
        result = run(**inputs)
    for name in ('xpos', 'xquat', 'velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, name)[mask], inputs[name][mask])
    np.testing.assert_array_equal(result.inv_mass[mask], 0)
    np.testing.assert_array_equal(result.inv_inertia[mask], 0)
    np.testing.assert_array_equal(result.inertia[mask], 0 if kind == 'massless' else baseline.inertia[mask])
    for actual, original in zip(result, baseline, strict=True):
        np.testing.assert_array_equal(actual[~mask], original[~mask])


def test_spherical_inertia(dtype):
    inputs = _inputs(dtype)
    inputs['inertia'] = 2 * np.eye(3, dtype=dtype)
    result = run(**inputs)
    _close(result.omega, inputs['omega'] + inputs['dt'][:, None, None] * inputs['torque'] / 2)


def test_singular_inertia(dtype):
    inputs = _inputs(dtype)
    inputs['inertia'][2, 1] = 0
    with pytest.raises(ValueError, match='positive definite'):
        run(**inputs)


def test_mixed_precision(dtype):
    inputs = _inputs(dtype)
    inputs['omega'] = inputs['omega'].astype(np.float32 if dtype == np.float64 else np.float64)
    with pytest.raises(ValueError, match='matching'):
        run(**inputs)


STATE = ('velocity', 'omega', 'xpos', 'xquat')
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    batches = count()
    compiler = compiled.namespace() if request.param == 'level2' else None

    def execute(kernel, args):
        if compiler is None:
            return kernel.simulate_batch(*args)
        folder = tmp_path / f'batch_{next(batches)}'
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return outputs

    return execute


def _step(launch, kernel, inputs):
    from neuron_sim.runtime import conv as _conv

    nenv, count = inputs['mass'].shape
    data = SimpleNamespace(nenv=nenv, body_inertia=inputs['inertia'], **inputs)
    batches = [launch(kernel, args) for args in kernel.batches(data)]
    assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.writes == FreeMotionResult._fields
    shapes = ((3, 3), (3, 3), (), (3,), (3,), (3,), (4,))
    return FreeMotionResult(*(np.concatenate(parts).reshape(-1, count, *shape)[:nenv]
                              for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True)))


def _check(actual, expected, inputs):
    locked = inputs['fixed'] | inputs['kinematic'] | (inputs['mass'] == 0)
    for name, value, target in zip(FreeMotionResult._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == np.float32
        if name in STATE or name.startswith('inv_'):
            original = inputs[name] if name in STATE else np.zeros_like(value)
            np.testing.assert_array_equal(value[locked].view(np.uint32), original[locked].view(np.uint32))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        ratio = np.zeros(value.shape, np.float64)
        ref = target[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - ref) / (1 + np.abs(ref))
        env, body, *component = np.unravel_index(ratio.argmax(), ratio.shape)
        report = (f'{name} ratio={ratio.max():.12g} fraction={ratio.max()/LIMIT:.9g} '
                  f'env={env} body={body} component={component}')
        assert ratio.max() <= LIMIT, report


def _case(kind, nenv, count):
    inputs = _inputs(np.float32, nenv, count)
    inputs.update(fixed=np.zeros((nenv, count), bool), kinematic=np.zeros((nenv, count), bool))
    if kind == 'gravity':
        for name in ('force', 'torque', 'omega', 'velocity'):
            inputs[name].fill(0)
    elif kind == 'gyro':
        inputs['torque'].fill(0)
        inputs['inertia'][:] = np.diag([2, 3, 4])
        inputs['omega'][:] = [2, 3, 4]
    elif kind == 'torque':
        inputs['omega'].fill(0)
        inputs['torque'] *= 10
    elif kind == 'spin':
        inputs['xquat'][:] = [.5, -.5, .5, .5]
        inputs['omega'][:] = [0, 0, 2]
        inputs['torque'].fill(0)
        inputs['inertia'][:] = np.diag([2, 3, 4])
        inputs['dt'][:] = 4
    elif kind == 'mixed':
        mode = np.indices((nenv, count)).sum(axis=0) % 4
        inputs['fixed'][:] = mode == 1
        inputs['kinematic'][:] = mode == 2
        inputs['mass'][mode == 3] = 0
        inputs['inertia'][mode == 3] = 0
        inputs['xpos'][mode != 0, 1] = -0.
    elif kind == 'locked':
        inputs['fixed'][:] = True
        inputs['inertia'].fill(0)
        inputs['force'].fill(np.inf)
        inputs['torque'].fill(np.nan)
    elif kind == 'nonfinite':
        inputs['force'][-1, 0, 0] = np.nan
        inputs['velocity'][0, -1, 1] = -np.inf
        inputs['xpos'][nenv // 2, 0, 2] = np.inf
    return inputs


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,count', [(1, 1), (7, 3), (129, 5)])
@pytest.mark.parametrize('kind', ['random', 'gravity', 'gyro', 'torque', 'spin', 'mixed', 'locked', 'nonfinite'])
def test_motion(launch, nenv, count, kind):
    from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion

    inputs = _case(kind, nenv, count)
    with np.errstate(invalid='ignore'):
        result = _step(launch, maximal_free_motion.build(count), inputs)
        expected = run(**inputs)
    _check(result, expected, inputs)
    if kind in ('gravity', 'spin'):
        np.testing.assert_array_equal(result.omega, inputs['omega'])
    if kind == 'random':
        rows = [_reference(**{name: field[env if name in ('gravity', 'dt') else (env, body)].astype(np.float64)
                              for name, field in inputs.items() if name not in ('fixed', 'kinematic')})
                for env, body in np.ndindex(nenv, count)]
        reference = [np.asarray(values).reshape(field.shape)
                     for values, field in zip(zip(*rows, strict=True), result, strict=True)]
        _check(result, reference, inputs)


@pytest.mark.simulator
def test_continuous(launch):
    from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion

    kernel = maximal_free_motion.build(5)
    inputs = _case('mixed', 129, 5)
    reference = inputs.copy()
    for _ in range(4):
        inputs['force'] = -inputs['force']
        inputs['dt'] = inputs['dt'] * np.float32(.9)
        reference.update(force=inputs['force'], dt=inputs['dt'])
        actual = _step(launch, kernel, inputs)
        expected = run(**reference)
        _check(actual, expected, inputs)
        for name in STATE:
            inputs[name] = getattr(actual, name)
            reference[name] = getattr(expected, name)


@pytest.mark.simulator
def test_grouped_random(launch):
    from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion

    inputs = _case('random', 2048, 5)
    actual = _step(launch, maximal_free_motion.build(5, G=4), inputs)
    _check(actual, run(**inputs), inputs)
