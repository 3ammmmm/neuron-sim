"""Dense angular projection and analytic free-motion checks.

Compare the resident projection and its compiled trn2 program.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_axis_alignment.reference import run


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def _reference_inputs(dtype, count=1):
    vectors = np.zeros((count, 2, 3), dtype=dtype)
    quat = np.zeros((count, 2, 4), dtype=dtype)
    quat[..., 0] = 1
    axes = vectors.copy()
    axes[..., 2] = [2, 3]
    inverse = np.broadcast_to(np.eye(3), (count, 2, 3, 3)).astype(dtype)
    return dict(xpos=vectors.copy(), xquat=quat, velocity=vectors.copy(), omega=vectors.copy(),
                inv_inertia=inverse, local_axis=axes, dt=0.25, beta=0.25, compliance=0.)


def _dense(xpos, xquat, velocity, omega, inv_inertia, local_axis, dt, beta, compliance):
    inverse = np.zeros((6, 6))
    axes = np.empty((2, 3))
    rotations = np.empty((2, 3, 3))
    for body, rotation in enumerate(rotations):
        mujoco.mju_quat2Mat(rotation.ravel(), xquat[body])
        axes[body] = rotation @ local_axis[body] / np.linalg.norm(local_axis[body])
        block = slice(3 * body, 3 * body + 3)
        inverse[block, block] = rotation @ inv_inertia[body] @ rotation.T
    seed = rotations[0, :, 1 if abs(local_axis[0, 1]) < np.linalg.norm(local_axis[0]) / 2 else 2]
    second = np.cross(axes[0], seed)
    second /= np.linalg.norm(second)
    tangents = np.array([np.cross(second, axes[0]), second])
    jacobian = np.hstack((-tangents, tangents))
    normal = np.cross(*axes)
    angle = 2 * np.arctan2(np.linalg.norm(axes[1] - axes[0]), np.linalg.norm(axes.sum(axis=0)))
    error = tangents @ (normal / np.linalg.norm(normal) * angle)
    relative = jacobian @ omega.ravel()
    bias = error * beta / dt
    response = jacobian @ inverse @ jacobian.T + np.eye(2) * compliance / dt**2
    impulse = np.linalg.solve(response, -relative - bias)
    angular = jacobian.T @ impulse
    spin = omega + (inverse @ angular).reshape(2, 3)
    position = xpos.copy()
    orientation = xquat.copy()
    for body, rotation in enumerate(rotations):
        if inv_inertia[body].any():
            position[body] += dt * velocity[body]
            mujoco.mju_quatIntegrate(orientation[body], rotation.T @ spin[body], dt)
    return dict(axes=axes, tangents=tangents, error=error, relative_velocity=relative, bias=bias,
                response=response, impulse=impulse, angular_impulse=angular.reshape(2, 3), omega=spin,
                xpos=position, xquat=orientation)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_dense_projection(dtype, count):
    rng = np.random.default_rng(40)
    data = _reference_inputs(dtype, count)
    for name in ('xpos', 'velocity', 'omega'):
        data[name][:] = rng.normal(scale=0.4, size=data[name].shape)
    quat = rng.normal(size=(count, 2, 4))
    quat[..., 0] += 3
    data['xquat'][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    data['local_axis'] += rng.normal(size=(count, 2, 3))
    factor = rng.normal(scale=0.3, size=(count, 2, 3, 3))
    data['inv_inertia'] += factor @ factor.swapaxes(-1, -2)
    data['inv_inertia'][1::4, 0] = 0
    data['inv_inertia'][2::4, 1] = 0
    data.update(dt=rng.uniform(0.2, 0.5, count).astype(dtype), beta=rng.uniform(0.05, 0.2, count).astype(dtype),
                compliance=rng.uniform(0, 0.05, count).astype(dtype))
    snapshot = {name: value.copy() for name, value in data.items()}
    refs = [_dense(**{name: value[index].astype(float) for name, value in data.items()}) for index in range(count)]
    result = run(**data)
    assert not result.no_response.any()
    assert result.no_response.dtype == bool
    for name, value in snapshot.items():
        np.testing.assert_array_equal(data[name], value)
    for name in refs[0]:
        actual = getattr(result, name)
        assert actual.dtype == dtype
        _reference_check(actual, [ref[name] for ref in refs])
    fixed = ~np.any(data['inv_inertia'], axis=(-2, -1))
    for name in ('omega', 'xpos', 'xquat'):
        np.testing.assert_array_equal(getattr(result, name)[fixed], data[name][fixed])
    np.testing.assert_array_equal(result.velocity, data['velocity'], strict=True)
    np.testing.assert_array_equal(result.angular_impulse[:, 0], -result.angular_impulse[:, 1])


@pytest.mark.parametrize('compliance', [0., 0.125])
def test_free_twist(dtype, compliance):
    data = _reference_inputs(dtype)
    data['velocity'][0] = [[1, -3, 4], [-2, 3, -1]]
    data['omega'][0, :, 2] = [-2, 3]
    data['xquat'][0, 1] = [0, 0, 0, 1]
    data['compliance'] = compliance
    result = run(**data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    np.testing.assert_array_equal(result.xpos, data['velocity'] / 4)
    _reference_check(result.xquat, [[[np.cos(.25), 0, 0, -np.sin(.25)], [-np.sin(.375), 0, 0, np.cos(.375)]]])


def test_world_axis_twist(dtype):
    data = _reference_inputs(dtype)
    data['xquat'][0, 0] = 0.5
    data['local_axis'][0, 1] = [3, 0, 0]
    data['omega'][0, :, 0] = [2, -4]
    result = run(**data)
    assert not result.no_response[0]
    np.testing.assert_array_equal(result.axes[0], [[1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(result.angular_impulse, 0)
    np.testing.assert_array_equal(result.omega, data['omega'])
    low = (np.cos(.25) - np.sin(.25)) / 2
    high = (np.cos(.25) + np.sin(.25)) / 2
    _reference_check(result.xquat[0], [[low, high, low, high], [np.cos(.5), -np.sin(.5), 0, 0]])


@pytest.mark.parametrize('fixed', [None, 0, 1])
@pytest.mark.parametrize('compliance', [0., 0.0625])
def test_reference_parallel_rate(dtype, fixed, compliance):
    data = _reference_inputs(dtype)
    data['compliance'] = compliance
    data['omega'][0] = [[1, 2, 3], [-2, 1, -4]]
    if fixed is not None:
        data['inv_inertia'][0, fixed] = 0
    result = run(**data)
    assert not result.no_response[0]
    moment = np.array([3, 1, 0]) / ((2 if fixed is None else 1) + compliance * 16)
    _reference_check(result.angular_impulse, [[-moment, moment]])
    np.testing.assert_array_equal(result.omega[..., 2], data['omega'][..., 2])
    np.testing.assert_array_equal(result.error, 0)


@pytest.mark.parametrize('angle', [-2.2, 0.6, np.pi / 2])
def test_tilt_correction(dtype, angle):
    data = _reference_inputs(dtype)
    data['inv_inertia'][0, 0] = 0
    data['xquat'][0, 1] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    result = run(**data)
    _reference_check(result.omega[0, 1], [-angle, 0, 0])
    _reference_check(result.xquat[0, 1], [np.cos(.375 * angle), np.sin(.375 * angle), 0, 0])


def test_no_response(dtype):
    data = _reference_inputs(dtype, 6)
    data['omega'][:, 1] = [2, 3, 4]
    data['velocity'][:] = 1
    data['inv_inertia'][0] = 0
    data['inv_inertia'][1] = np.diag([1, 0, 1])
    data['local_axis'][2, 1] *= -1
    data['local_axis'][3, 0] = 0
    data.update(valid=np.arange(6) != 4, dt=np.array([1, 1, 1, 1, 0, 1]), compliance=1)
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.no_response, np.arange(6) < 5)
    for name in ('omega', 'velocity', 'xquat', 'xpos'):
        np.testing.assert_array_equal(getattr(result, name)[:5], data[name][:5], strict=True)
    for field in (result.bias, result.impulse, result.angular_impulse):
        np.testing.assert_array_equal(field[:5], 0)
    _reference_check(result.angular_impulse[5, 1], [-2 / 3, -1, 0])


@pytest.mark.parametrize('field,value', [('dt', 0), ('compliance', -1), ('valid', 1)])
def test_invalid_parameters(dtype, field, value):
    data = _reference_inputs(dtype)
    data[field] = value
    with pytest.raises(ValueError):
        run(**data)


def _kernel_inputs(count):
    rng = np.random.default_rng(140)
    vectors = (count, 2, 3)
    data = {name: rng.normal(scale=.4, size=vectors).astype(np.float32)
            for name in ('xpos', 'velocity', 'omega')}
    quat = np.zeros((count, 2, 4), np.float32)
    quat[..., 0] = 1
    axis = np.zeros(vectors, np.float32)
    axis[..., 2] = [2, 3]
    inertia = np.broadcast_to(np.eye(3), (*vectors, 3)).astype(np.float32)
    step = np.full(count, .25, np.float32)
    beta = step.copy()
    compliance = np.full(count, .0625, np.float32)
    valid = np.ones(count, bool)
    if count == 1:
        quat[0, 0] = .5
        axis[0, 1] = [3, 0, 0]
        data['omega'][0] = [[2, 0, 0], [-4, 0, 0]]
    elif count == 3:
        axis[:, 1, 2] = -1
        axis[:, 1, 0] = [1e-16, 1e-4, 1e-3]
    elif count == 7:
        inertia[0] = 0
        inertia[1] = np.diag([1, 0, 1])
        axis[2, 1] *= -1
        axis[3, 0] = 0
        valid[4], step[4] = False, 0
        data['omega'][5] = [[1, 2, 3], [-2, 1, -4]]
        inertia[6, 0] = 0
        compliance[6] = 0
        data['omega'][6] = 0
        quat[6, 1] = [np.cos(1.1), -np.sin(1.1), 0, 0]
    else:
        quat[:] = rng.normal(size=quat.shape)
        quat[..., 0] += 3
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        axis += rng.normal(size=vectors)
        factor = rng.normal(scale=.3, size=inertia.shape)
        inertia += factor @ factor.swapaxes(-1, -2)
        inertia[1::4, 0] = 0
        inertia[2::4, 1] = 0
        step[:] = rng.uniform(.2, .5, count)
        beta[:] = rng.uniform(.05, .2, count)
        compliance[:] = rng.uniform(0, .05, count)
    return dict(data, xquat=quat, local_axis=axis, inv_inertia=inertia, beta=beta, dt=step,
                compliance=compliance, valid=valid)


def _kernel_check(name, actual, expected):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == np.float32 and actual.shape == reference.shape
    bound = 16 * np.finfo(np.float32).eps * (1 + abs(reference))
    ratio = abs(actual - reference) / bound
    assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def project(request, tmp_path_factory):
    from neuron_sim.constraint.maximal.maximal_axis_alignment import kernel as maximal_axis_alignment
    from neuron_sim.runtime import conv as _conv

    kernel = maximal_axis_alignment.build()
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    cache = {}

    def execute(count):
        if count in cache:
            return cache[count]
        data = _kernel_inputs(count)
        expected = run(**data)
        assert kernel.writes == expected._fields
        batches = []
        for args in kernel.batches(SimpleNamespace(nenv=count, **data)):
            if request.param == 'nki':
                outputs = kernel.simulate_batch(*args)
            else:
                from tests.support import compiled

                folder = tmp_path_factory.mktemp('axis')
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            batches.append(outputs)
        fields = {}
        for name, target, chunks in zip(kernel.writes, expected, zip(*batches, strict=True), strict=True):
            value = np.concatenate(chunks).reshape(-1, *target.shape[1:])[:count]
            if name == 'no_response':
                np.testing.assert_array_equal(value, target.astype(np.int32), strict=True)
            else:
                _kernel_check(name, value, target)
            fields[name] = value
        frozen = expected.no_response[:, None] | ~data['inv_inertia'].any(axis=(-2, -1))
        for name in ('omega', 'xpos', 'xquat'):
            np.testing.assert_array_equal(fields[name][frozen].view(np.uint32), data[name][frozen].view(np.uint32))
        np.testing.assert_array_equal(fields['velocity'].view(np.uint32), data['velocity'].view(np.uint32))
        np.testing.assert_array_equal(fields['angular_impulse'][:, 0], -fields['angular_impulse'][:, 1])
        cache[count] = SimpleNamespace(**fields)
        return cache[count]

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        yield execute


@pytest.mark.simulator
@pytest.mark.compiled
def test_world_twist(project):
    result = project(1)
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.omega[0], [[2, 0, 0], [-4, 0, 0]])
    low, high = (np.cos(.25) - np.sin(.25)) / 2, (np.cos(.25) + np.sin(.25)) / 2
    _kernel_check('twist', result.xquat[0], [[low, high, low, high], [np.cos(.5), -np.sin(.5), 0, 0]])


@pytest.mark.simulator
@pytest.mark.compiled
def test_rigid_rank_before_softening(project):
    result = project(7)
    np.testing.assert_array_equal(result.no_response[:2], 1)
    response = result.response[0]
    np.testing.assert_array_equal(response, response[0, 0] * np.eye(2))
    _kernel_check('softness', response, np.eye(2))
    np.testing.assert_array_equal(result.impulse[:2], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_antiparallel_missing_disabled(project):
    result = project(7)
    np.testing.assert_array_equal(result.no_response[2:5], 1)
    np.testing.assert_array_equal(result.bias[:5], 0)
    np.testing.assert_array_equal(result.angular_impulse[:5], 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_parallel_rate(project):
    result = project(7)
    np.testing.assert_array_equal(result.error[5], 0)
    _kernel_check('parallel', result.angular_impulse[5, 1], [1, 1/3, 0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_opposite_direction_cutoff(project):
    result = project(3)
    np.testing.assert_array_equal(result.no_response, [1, 1, 0])
    _kernel_check('small cross', result.error[0], [np.pi, 0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_prescribed_end(project):
    result = project(7)
    _kernel_check('tilt', result.omega[6, 1], [2.2, 0, 0])
    _kernel_check('orientation', result.xquat[6, 1], [np.cos(.825), -np.sin(.825), 0, 0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_dynamic_tail(project):
    result = project(129)
    assert not result.no_response.any()
    assert not np.array_equal(result.xquat[-1], result.xquat[0])
