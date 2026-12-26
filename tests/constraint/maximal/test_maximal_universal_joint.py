"""Independent pose differences and dense projection for a universal joint.

Exercise the same physical inputs on both NKI execution paths.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_universal_joint.reference import run
from neuron_sim.constraint.maximal.maximal_universal_joint import reference as numpy_ref
from tests.support import compiled
from tests.support.fixtures import assert_fields


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _inputs(dtype, count=7):
    rng = np.random.default_rng(11031)
    shape = (count, 2, 3)
    quat = rng.normal(size=(count, 2, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    frame = np.array([[_rotation(body) for body in pair] for pair in quat])
    inertia = frame @ np.diag([0.45, 0.9, 1.7]) @ frame.swapaxes(-1, -2)
    basis, _ = np.linalg.qr(rng.normal(size=(count, 3, 3)))
    axes = basis[:, :2].copy()
    axes[:, 1] += rng.uniform(-0.9, 0.9, (count, 1)) * axes[:, 0]
    axes *= rng.uniform(0.2, 3, (count, 2, 1))
    values = dict(xpos=rng.normal(size=shape), xquat=quat, local_anchor=rng.uniform(-0.5, 0.5, shape),
                  local_axis=np.einsum('ebji,ebj->ebi', frame, axes), inv_inertia=inertia,
                  inv_mass=rng.uniform(0.5, 1.5, (count, 2)), velocity=rng.normal(size=shape),
                  omega=rng.normal(size=shape), beta=rng.uniform(0, 0.08, count), dt=rng.uniform(0.05, 0.1, count))
    return {name: value.astype(dtype) for name, value in values.items()} | {'valid': np.ones(count, bool)}


def _geometry(xpos, xquat, local_anchor, local_axis):
    frame = np.array([_rotation(body) for body in xquat])
    anchors = xpos + np.einsum('bij,bj->bi', frame, local_anchor)
    axes = np.einsum('bij,bj->bi', frame, local_axis)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    def displaced(delta):
        moved = anchors.copy()
        rotated = axes.copy()
        for body, change in enumerate(delta.reshape(2, 6)):
            quat = np.array([1., 0., 0., 0.])
            mujoco.mju_quatIntegrate(quat, change[3:], 1.)
            rotation = _rotation(quat)
            moved[body] = xpos[body] + change[:3] + rotation @ (anchors[body] - xpos[body])
            rotated[body] = rotation @ axes[body]
        return np.r_[moved[1] - moved[0], rotated[0] @ rotated[1]]

    step = 0.001
    jacobian = np.empty((4, 12))
    for column, delta in enumerate(step * np.eye(12)):
        near = displaced(delta) - displaced(-delta)
        far = displaced(2 * delta) - displaced(-2 * delta)
        jacobian[:, column] = (8 * near - far) / (12 * step)
    return anchors, axes, displaced(np.zeros(12)), jacobian


def _reference(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass, beta, dt, valid):
    anchors, axes, error, jacobian = _geometry(xpos, xquat, local_anchor, local_axis)
    inverse = np.zeros((12, 12))
    for body, start in enumerate((0, 6)):
        inverse[start:start + 3, start:start + 3] = inv_mass[body] * np.eye(3)
        inverse[start + 3:start + 6, start + 3:start + 6] = inv_inertia[body]
    twist = np.hstack((velocity, omega)).ravel()
    relative = jacobian @ twist
    response = jacobian @ inverse @ jacobian.T
    bias = beta * error / dt if valid else np.zeros(4)
    impulse = np.linalg.solve(response, -relative - bias) if valid else np.zeros(4)
    updated = (twist + inverse @ jacobian.T @ impulse).reshape(2, 6)
    return anchors, axes, error, jacobian, relative, bias, response, impulse, updated[:, :3], updated[:, 3:]


def _close(actual, expected):
    assert_fields({'solve_m_residual': actual}, {'solve_m_residual': expected}, 'solve_m', dtype=actual.dtype)


def _reference_check(inputs):
    before = {key: value.copy() for key, value in inputs.items()}
    expected = [_reference(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
                for index in range(len(inputs['valid']))]
    result = run(**inputs)
    for key, value in before.items():
        np.testing.assert_array_equal(inputs[key], value)
    assert result.no_response.dtype == np.bool_
    np.testing.assert_array_equal(result.no_response, ~inputs['valid'])
    for actual, rows in zip(result[:-1], zip(*expected, strict=True), strict=True):
        assert actual.dtype == inputs['xpos'].dtype
        _close(actual, np.asarray(rows))
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_eccentric_dense_projection(dtype, count):
    result = _reference_check(_inputs(dtype, count))
    assert np.all(np.linalg.norm(result.response[:, :3, 3], axis=1) > 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed', [0, 1])
def test_prescribed_motion(dtype, fixed):
    inputs = _inputs(dtype)
    inputs['inv_mass'][:, fixed] = 0
    inputs['inv_inertia'][:, fixed] = 0
    result = _reference_check(inputs)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[:, fixed], inputs[field][:, fixed])


def _orthogonal(dtype, count=1):
    inputs = _inputs(dtype, count)
    inputs['xquat'][:] = [1, 0, 0, 0]
    inputs['local_axis'][:] = [[2, 0, 0], [0, -3, 0]]
    inputs['local_anchor'][:] = [[0.5, -0.25, 0], [0, 0.5, 0.25]]
    inputs['xpos'][:] = -inputs['local_anchor']
    return inputs


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('spin', [(0, 0, 0), (1, 0, 0), (0, -2, 0), (1, -2, 0)])
def test_free_relative_spin(dtype, spin):
    inputs = _orthogonal(dtype)
    inputs['omega'][:] = [[0, 0, 0], spin]
    inputs['velocity'][:] = -np.cross(inputs['omega'], inputs['local_anchor'])
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.velocity, inputs['velocity'])
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_centered_forbidden_spin(dtype):
    inputs = _orthogonal(dtype)
    inputs['local_anchor'].fill(0)
    inputs['xpos'].fill(0)
    inputs['velocity'].fill(0)
    inputs['omega'][:] = [[0, 0, 1], [0, 0, -3]]
    inputs['inv_inertia'][:] = np.eye(3)
    result = _reference_check(inputs)
    _close(result.omega, np.array([[[0., 0., -1.], [0., 0., -1.]]]))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('end', [0, 1])
def test_axis_reversal(dtype, end):
    inputs = _inputs(dtype)
    original = _reference_check(inputs)
    inputs['local_axis'][:, end] *= -1
    flipped = _reference_check(inputs)
    _close(flipped.impulse[:, 3], -original.impulse[:, 3])
    _close(flipped.velocity, original.velocity)
    _close(flipped.omega, original.omega)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bias_only(dtype):
    inputs = _inputs(dtype)
    inputs['velocity'].fill(0)
    inputs['omega'].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.relative_velocity, 0)
    assert np.any(result.impulse[:, 3] != 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_degeneracy(dtype):
    inputs = _orthogonal(dtype, 9)
    axes = inputs['local_axis']
    axes[0, 0] = 0
    axes[1, 1] = [0, 1e-17, 0]
    axes[2:5, 1] = [[1, 0, 0], [-1, 0, 0], [1, np.finfo(dtype).eps, 0]]
    inputs['inv_inertia'][5:7] = 0
    inputs['inv_mass'][5] = 0
    inputs['valid'][7] = False
    inputs['dt'][7] = 0
    with np.errstate(all='raise'):
        result = run(**inputs)
    np.testing.assert_array_equal(result.no_response, np.arange(9) < 8)
    for field in result:
        assert np.isfinite(field).all()
    np.testing.assert_array_equal(result.impulse[:8], 0)
    np.testing.assert_array_equal(result.bias[:8], 0)
    for field in ('velocity', 'omega'):
        np.testing.assert_array_equal(getattr(result, field)[:8], inputs[field][:8])
    expected = _reference(**{key: value[-1].astype(np.float64) for key, value in inputs.items()})
    for field, reference in zip(result[:-1], expected, strict=True):
        _close(field[-1], reference)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotation_only_one_end_is_singular(dtype):
    inputs = _inputs(dtype)
    inputs['inv_mass'].fill(0)
    inputs['inv_inertia'][:, 0] = 0
    result = run(**inputs)
    assert result.no_response.all()
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, inputs['omega'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_scalar_controls(dtype):
    inputs = _inputs(dtype)
    inputs['beta'].fill(0.125)
    inputs['dt'].fill(0.25)
    result = run(**(inputs | dict(beta=0.125, dt=0.25, valid=True)))
    for index in range(len(inputs['valid'])):
        expected = _reference(**{key: value[index].astype(np.float64) for key, value in inputs.items()})
        _close(result.impulse[index], expected[7])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_zero_gain(dtype):
    inputs = _inputs(dtype)
    inputs['valid'][::2] = False
    inputs['dt'][::2] = 0
    inputs['beta'].fill(0)
    result = _reference_check(inputs)
    np.testing.assert_array_equal(result.bias, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [('valid', 1), ('dt', 0), ('dt', -1)])
def test_invalid_controls(dtype, field, value):
    inputs = _inputs(dtype)
    inputs[field] = value
    with pytest.raises(ValueError, match='boolean valid and positive dt'):
        run(**inputs)


LIMIT = 16 * np.finfo(np.float32).eps
CASES = ('free_first', 'free_second', 'free_both', 'forbidden', 'dense', 'fixed_first', 'fixed_second',
         'bias', 'reversed', 'tiny', 'parallel', 'rank', 'spectrum', 'disabled', 'nonfinite', 'tail')


def _case(name):
    if name.startswith('free'):
        data = _orthogonal(np.float32)
        data['omega'][:] = 0
        data['omega'][0, 1] = (name != 'free_second', -2 * (name != 'free_first'), 0)
        data['velocity'][:] = -np.cross(data['omega'], data['local_anchor'])
        return data
    if name in ('forbidden', 'tiny', 'parallel', 'spectrum'):
        data = _orthogonal(np.float32, 7)
        if name == 'tiny':
            data['local_axis'][:4, 0] = [[0, 0, 0], [0, 1e-17, 0], [1e-14, 0, 0], [1e-15, 0, 0]]
        elif name == 'parallel':
            data['local_axis'][:3, 1] = [[1, 0, 0], [-1, 0, 0], [1, 1e-5, 0]]
        else:
            data['xpos'].fill(0)
            data['local_anchor'].fill(0)
            data['inv_mass'].fill(1)
            data['inv_inertia'][:] = np.eye(3)
            data['velocity'].fill(0)
            data['omega'][:] = [[0, 0, 1], [0, 0, -3]]
            if name == 'spectrum':
                data['inv_inertia'][:, :, 2, 2] = np.exp2(np.arange(-24, -17))[:, None]
        return data
    data = _inputs(np.float32, 137 if name == 'tail' else 17)
    if name.startswith('fixed'):
        end = int(name == 'fixed_second')
        data['inv_mass'][:, end] = 0
        data['inv_inertia'][:, end] = 0
    elif name == 'bias':
        data['velocity'].fill(0)
        data['omega'].fill(0)
    elif name == 'reversed':
        data['local_axis'][::2, 1] *= -1
        data['beta'].fill(0)
    elif name == 'rank':
        data['inv_mass'][:12] = 0
        data['inv_inertia'][:12, 0] = 0
        data['inv_inertia'][8:15] = 0
    elif name in ('disabled', 'nonfinite'):
        data['valid'][::2] = False
        data['dt'][::2] = 0
        if name == 'nonfinite':
            data['xpos'][0, 0, 1] = np.nan
            data['xpos'][2, 1, 2] = np.inf
            data['beta'][4] = np.nan
            data['dt'][6] = -np.inf
    return data


def _compiled(kernel, args, folder):
    compiler = compiled.fresh()
    folder.mkdir()
    neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert neff and Path(neff).stat().st_size > 0
    return outputs


def _kernel_check(case, data, outputs):
    from neuron_sim.constraint.maximal.maximal_universal_joint import kernel as joint
    with np.errstate(invalid='ignore'):
        reference = numpy_ref.run(**data)
    assert joint.BINDING.writes == reference._fields
    worst = (-1., '', ())
    got = {}
    for name, target in reference._asdict().items():
        chunks = [batch[name] for batch in outputs]
        assert all(chunk.dtype == (np.int32 if name == 'no_response' else np.float32) for chunk in chunks)
        value = np.concatenate(chunks).reshape(-1, *target.shape[1:])[:len(target)]
        got[name] = value
        if name == 'no_response':
            np.testing.assert_array_equal(value, target)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(value), finite)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = abs(value[finite].astype(np.float64) - target[finite]) / (abs(target[finite].astype(float)) + 1)
        where = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[where]), name, where))
    assert worst[0] <= LIMIT, worst
    fixed = (data['inv_mass'] == 0) & (data['inv_inertia'] == 0).all(axis=(-1, -2))
    unchanged = fixed | reference.no_response[:, None] | case.startswith('free')
    for name in ('velocity', 'omega'):
        np.testing.assert_array_equal(got[name][unchanged], data[name][unchanged])
    for name in ('bias', 'impulse'):
        inactive = reference.no_response
        np.testing.assert_array_equal(got[name][inactive], getattr(reference, name)[inactive])
    if case.startswith('free'):
        np.testing.assert_array_equal(got['impulse'], 0)
        np.testing.assert_array_equal(got['no_response'], 0)
    if case == 'forbidden':
        assert np.max(abs(got['omega'][:, :, 2] + 1)) / 2 <= LIMIT
    if case == 'spectrum':
        np.testing.assert_array_equal(got['no_response'], np.arange(7) < 4)
        assert np.all(got['impulse'][4:, 3] != 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', ['level1', 'level2'])
def test_projection(case, level, tmp_path):
    from neuron_sim.constraint.maximal.maximal_universal_joint import kernel as joint
    from tests.support import kernel_contract_checks as _testing
    data = _case(case)
    state = SimpleNamespace(nenv=len(data['valid']), **data)
    kernel = joint.build()
    outputs = []
    for index, args in enumerate(kernel.batches(state)):
        if level == 'level1':
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            result = _compiled(kernel, args, tmp_path / str(index))
        outputs.append(dict(zip(kernel.writes, result, strict=True)))
    _kernel_check(case, data, outputs)
