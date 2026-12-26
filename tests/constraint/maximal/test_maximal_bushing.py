"""Closed-form bushings and an independent spatial Jacobian reference.

Physical batches of the bushing kernel, including step-to-step device state feedback.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.constraint.maximal.maximal_bushing import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_bushing.reference import run
from neuron_sim.types import Model, Option


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    if scale is None:
        scale = abs(expected)
    ratio = abs(actual - expected) / (16 * np.finfo(actual.dtype).eps * (1 + scale))
    assert np.max(ratio) <= 1, np.max(ratio)


def _pair(dtype):
    zeros = np.zeros((1, 2, 3), dtype=dtype)
    quat = np.array([[[1, 0, 0, 0]] * 2], dtype=dtype)
    return dict(xpos=zeros.copy(), xquat=quat, velocity=zeros.copy(), omega=zeros.copy(),
                mass=np.array([2, 4], dtype=dtype), inertia=np.eye(3, dtype=dtype),
                local_pos=zeros.copy(), local_quat=quat.copy(), stiffness=np.eye(6, dtype=dtype),
                damping=np.eye(6, dtype=dtype), dt=0.125)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('angle', [np.pi / 3, np.pi])
def test_pure_torsion(dtype, sign, angle):
    data = _pair(dtype)
    scalar = 0 if angle == np.pi else np.cos(angle / 2)
    data['local_quat'][0, 1] = [sign * scalar, 0, sign * np.sin(angle / 2), 0]
    data['stiffness'][4, 4] = 2
    result = run(**data)
    _check(result.error, [[0, 0, 0, 0, angle, 0]])
    _check(result.elastic_energy, [angle ** 2])
    _check(result.torque[0], [[0, 2 * angle, 0], [0, -2 * angle, 0]])
    np.testing.assert_array_equal(result.force, 0)
    np.testing.assert_array_equal(result.dissipation_rate, 0)


@pytest.mark.parametrize('matrix', ['stiffness', 'damping'])
@pytest.mark.parametrize('angular', [False, True])
def test_cross_block(dtype, matrix, angular):
    data = _pair(dtype)
    data[matrix][0, 5] = data[matrix][5, 0] = -0.5
    if matrix == 'damping':
        data['omega' if angular else 'velocity'][0, 1, 2 if angular else 0] = 1
    elif angular:
        data['xquat'][0, 1] = [np.cos(0.5), 0, 0, np.sin(0.5)]
    else:
        data['xpos'][0, 1, 0] = 1
    result = run(**data)
    axial, twist = (0.5, -1) if angular else (-1, 0.5)
    _check(result.force[0], [[-axial, 0, 0], [axial, 0, 0]])
    _check(result.torque[0], [[0, 0, -twist], [0, 0, twist]])
    _check(result.elastic_energy, [0.5 if matrix == 'stiffness' else 0])
    _check(result.dissipated_energy, [0.125 if matrix == 'damping' else 0])


def test_separated_mounts_rigid_motion(dtype):
    data = _pair(dtype)
    data['local_pos'][0] = [[0, 1, 0], [0, 2, 0]]
    data['xpos'][0, 1, 0] = 3
    data['velocity'][0] = [[1, 2, 0], [1, 8, 0]]
    data['omega'][:] = [0, 0, 2]
    result = run(**data)
    np.testing.assert_array_equal(result.relative_velocity, 0)
    np.testing.assert_array_equal(result.dissipation_rate, 0)
    np.testing.assert_array_equal(result.force[0], [[3, 1, 0], [-3, -1, 0]])
    np.testing.assert_array_equal(result.torque[0], [[0, 0, -3], [0, 0, 6]])


@pytest.mark.parametrize('mode', ['fixed', 'massless', 'both'])
def test_prescribed_motion(dtype, mode):
    data = _pair(dtype)
    data['velocity'][0, 0, 1] = 2
    if mode == 'massless':
        data['mass'][0] = 0
    else:
        data['fixed'] = [True, mode == 'both']
    result = run(**data)
    np.testing.assert_array_equal(result.force[0], [[0, -2, 0], [0, 2, 0]])
    np.testing.assert_array_equal(result.velocity[0, 1, 1], 0 if mode == 'both' else 1 / 16)
    for name in ('xpos', 'xquat', 'omega', 'velocity'):
        ends = 2 if mode == 'both' else 1
        np.testing.assert_array_equal(getattr(result, name)[:, :ends], data[name][:, :ends])


@pytest.mark.parametrize('valid', [True, False])
def test_zero_load(dtype, valid):
    data = _pair(dtype)
    data['valid'] = valid
    data['velocity'][:] = [1, 0, 0]
    if not valid:
        data['xpos'][0, 0, 2] = 1
        data['velocity'][0, 1, 0] = 2
    result = run(**data)
    for name in ('wrench', 'force', 'torque', 'elastic_energy', 'dissipation_rate', 'dissipated_energy'):
        np.testing.assert_array_equal(getattr(result, name), 0)
    np.testing.assert_array_equal(result.xpos, data['xpos'] + data['dt'] * data['velocity'])


def test_common_transform(dtype):
    data = _pair(dtype)
    data['xpos'][0, 1] = [1, 2, 3]
    data['local_pos'][0, 0] = [0, 1, 0]
    data['omega'][0, 0] = [1, 0, 0]
    data['velocity'][0, 1] = [2, -1, 3]
    data['local_quat'][0, 1] = [0.5, 0.5, -0.5, 0.5]
    data['stiffness'][1, 3] = data['stiffness'][3, 1] = 0.25
    base = run(**data)
    shift = np.array([3, -1, 2], dtype=dtype)
    for name in ('xpos', 'velocity', 'omega'):
        data[name] = np.roll(data[name], 1, axis=-1)
    data['xpos'] += shift
    data['xquat'][:] = 0.5
    moved = run(**data)
    for name in ('error', 'relative_velocity', 'wrench', 'elastic_energy', 'dissipated_energy'):
        _check(getattr(moved, name), getattr(base, name))
    for name in ('force', 'torque', 'velocity', 'omega', 'xpos'):
        expected = np.roll(getattr(base, name), 1, axis=-1)
        _check(getattr(moved, name), expected + shift if name == 'xpos' else expected)


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _reference(result, env, xpos, xquat, velocity, omega, mass, inertia, local_pos, local_quat,
               stiffness, damping, dt, fixed, valid):
    points, frames = np.empty((2, 3)), np.empty((2, 4))
    for end in range(2):
        mujoco.mju_mulPose(points[end], frames[end], xpos[end], xquat[end], local_pos[end], local_quat[end])
    basis = _rotation(frames[0]).T
    error = np.empty(6)
    error[:3] = basis @ (points[1] - points[0])
    mujoco.mju_subQuat(error[3:], frames[1], frames[0])
    jacobian = np.zeros((6, 12))
    for end, sign in enumerate((-1, 1)):
        first = 6 * end
        skew = np.cross(np.eye(3), points[1] - xpos[end])
        jacobian[:, first:first + 6] = sign * np.block([[basis, -basis @ skew], [np.zeros((3, 3)), basis]])
    twist = np.column_stack((velocity, omega)).ravel()
    relative = jacobian @ twist
    material = np.column_stack((stiffness, damping)) * valid
    inputs = np.concatenate((error, relative))
    wrench = -material @ inputs
    loads = (jacobian.T @ wrench).reshape(2, 6)
    energy = 0.5 * error @ stiffness @ error * valid
    loss = relative @ damping @ relative * valid
    _check(result.error[env], error)
    _check(result.relative_velocity[env], relative, abs(jacobian) @ abs(twist))
    _check(result.wrench[env], wrench, abs(material) @ abs(inputs))
    _check(result.force[env], loads[:, :3])
    _check(result.torque[env], loads[:, 3:], (abs(jacobian.T) @ abs(wrench)).reshape(2, 6)[:, 3:])
    _check(result.elastic_energy[env], energy)
    _check(result.dissipation_rate[env], loss)
    _check(result.dissipated_energy[env], dt * loss)
    for end in range(2):
        index = (env, end)
        if fixed[end]:
            for name, field in zip(('xpos', 'xquat', 'velocity', 'omega'), (xpos, xquat, velocity, omega), strict=True):
                np.testing.assert_array_equal(getattr(result, name)[index], field[end])
            continue
        rotation = _rotation(xquat[end])
        spin = rotation.T @ omega[end]
        net = rotation.T @ loads[end, 3:] - np.cross(spin, inertia[end] @ spin)
        updated = omega[end] + dt * (rotation @ np.linalg.solve(inertia[end], net))
        speed = velocity[end] + dt * loads[end, :3] / mass[end]
        quat = xquat[end].copy()
        mujoco.mju_quatIntegrate(quat, rotation.T @ updated, dt)
        _check(result.velocity[index], speed)
        _check(result.omega[index], updated)
        _check(result.xpos[index], xpos[end] + dt * speed)
        _check(result.xquat[index], quat / np.linalg.norm(quat))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_reference(dtype, nenv):
    rng = np.random.default_rng(5201)
    shape = (nenv, 2, 3)

    def rotations():
        quat = rng.normal(size=(nenv, 2, 4))
        return quat / np.linalg.norm(quat, axis=-1, keepdims=True)

    def material():
        factor = rng.uniform(-0.3, 0.3, (nenv, 6, 6))
        return factor @ factor.swapaxes(-1, -2)

    axes = rng.uniform(-0.5, 0.5, shape + (3,))
    fields = dict(xpos=rng.uniform(-0.5, 0.5, shape), xquat=rotations(), local_quat=rotations(),
                  local_pos=rng.uniform(-0.3, 0.3, shape), velocity=rng.uniform(-0.5, 0.5, shape),
                  omega=rng.uniform(-0.5, 0.5, shape), mass=rng.uniform(0.5, 2, shape[:2]),
                  inertia=np.eye(3) + axes @ axes.swapaxes(-1, -2), stiffness=material(), damping=material(),
                  dt=rng.uniform(0.001, 0.02, nenv))
    data = {name: value.astype(dtype) for name, value in fields.items()}
    data.update(valid=np.arange(nenv) % 9 != 4, fixed=np.arange(2 * nenv).reshape(-1, 2) % 11 == 5)
    for value in data.values():
        value.flags.writeable = False
    result = run(**data)
    assert all(field.dtype == dtype for field in result)
    for env in range(nenv):
        _reference(result, env, **{name: value[env].astype(np.float64) for name, value in data.items()})


STATE = ('velocity', 'omega', 'xpos', 'xquat')
GROUPS = [('error',), ('relative_velocity',), ('wrench',), ('force', 'torque'),
          ('elastic_energy', 'dissipation_rate', 'dissipated_energy'), STATE]


def _inputs(nenv):
    rng = np.random.default_rng(152 + nenv)

    def random(*shape):
        return rng.uniform(-.5, .5, (nenv, *shape)).astype(np.float32)

    def rotations():
        quat = random(2, 4)
        return quat / np.linalg.norm(quat, axis=-1, keepdims=True)

    def tensor(*shape):
        factor = random(*shape, shape[-1])
        return factor @ factor.swapaxes(-1, -2) + np.eye(shape[-1], dtype=np.float32)

    data = dict(xpos=random(2, 3), xquat=rotations(), velocity=random(2, 3), omega=random(2, 3),
                mass=1 + random(2), inertia=tensor(2, 3), local_pos=random(2, 3), local_quat=rotations(),
                stiffness=tensor(6), damping=tensor(6), dt=(1 + random()) / 32,
                fixed=np.zeros((nenv, 2), bool), valid=np.ones(nenv, bool))
    if nenv == 1:
        for name in ('xpos', 'velocity', 'omega', 'local_pos', 'damping'):
            data[name].fill(0)
        for name in ('xquat', 'local_quat'):
            data[name][:] = [1, 0, 0, 0]
        data['xpos'][0, 1, 0] = 1
        data['local_pos'][0, :, 1] = .25
        data['stiffness'][0] = np.eye(6)
        data['stiffness'][0, (0, 5), (5, 0)] = -.5
    else:
        data['stiffness'][0] = data['damping'][0] = 0
        data['valid'][1] = False
        data['fixed'][2, 0] = True
        data['mass'][3, 1] = 0
        data['inertia'][3, 1] = 0
        data['fixed'][4] = True
        data['xquat'][4:6] = [1, 0, 0, 0]
        data['local_quat'][4:6, 0] = [1, 0, 0, 0]
        data['local_quat'][4, 1] = [0, 0, -.8, .6]
        data['local_quat'][5, 1] = [-1, 0, 0, 0]
        data['stiffness'][6] = 0
        data['damping'][6] = np.eye(6)
        data['damping'][6, (1, 3), (3, 1)] = .375
    return data


class _Batch(SimpleNamespace):
    dtype = np.float32

    def replace(self, **updates):
        return _Batch(**(vars(self) | updates))


def _simulate(kernel, data, expected):
    import nki

    from neuron_sim.constraint.maximal.maximal_bushing import kernel as maximal_bushing
    from neuron_sim.runtime import conv as _conv

    buffers = {name: np.empty_like(value) for name, value in expected._asdict().items() if name not in STATE}
    model = Model(Option(), {}, {}, {}, np.float32)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
        result, info = _conv.run_segment(model, data.replace(**buffers), 'maximal_bushing')
    count = (data.nenv + 127) // 128
    assert launch.call_count == count
    assert all(call.args == (maximal_bushing.build(model).function,) for call in launch.call_args_list)
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('maximal_bushing', 'kernel')
    assert info['instructions'] == {key: value * count for key, value in kernel.instructions.items()}
    return {name: getattr(result, name) for name in expected._fields}


def _compiled(kernel, data, expected, tmp_path_factory):
    batches = []
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patcher.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

        for args in kernel.batches(data):
            folder = tmp_path_factory.mktemp('bushing')
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            counts = compiled.instruction_counts(folder)
            assert Path(neff).stat().st_size > 0
            assert counts['TENSOR_TENSOR'] > 0 and counts['COPY_PREDICATED'] > 0 and counts['TENSOR_REDUCE'] >= 4
            batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    result = {}
    for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        values = np.concatenate(parts).reshape(-1, *getattr(expected, name).shape[1:])
        assert len(values) == 128 * len(batches)
        np.testing.assert_array_equal(values[data.nenv:], np.broadcast_to(values[0], values[data.nenv:].shape))
        result[name] = values[:data.nenv]
    return result


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request):
    from neuron_sim.constraint.maximal.maximal_bushing import kernel as maximal_bushing
    from neuron_sim.runtime import conv as _conv

    kernel = maximal_bushing.build()
    assert kernel.writes == numpy_ref.BushingResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == 25
    return request.param, kernel


@pytest.fixture(scope='module', params=[1, 7, 129])
def frames(request, backend, tmp_path_factory):
    mode, kernel = backend
    nenv = request.param
    inputs = _inputs(nenv)
    reference = inputs.copy()
    frames = []
    for frame in range(2 if nenv == 129 else 1):
        if frame:
            inputs.update(stiffness=inputs['damping'].copy(), damping=inputs['stiffness'].copy(),
                          local_pos=-inputs['local_pos'], local_quat=inputs['local_quat'][:, ::-1].copy())
            reference.update({name: inputs[name] for name in ('stiffness', 'damping', 'local_pos', 'local_quat')})
        expected = numpy_ref.run(**reference)
        data = _Batch(nenv=nenv, **inputs)
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('device called the reference')):
            if mode == 'nki':
                actual = _simulate(kernel, data, expected)
            else:
                actual = _compiled(kernel, data, expected, tmp_path_factory)
        frames.append((data, actual, expected))
        inputs.update({name: actual[name] for name in STATE})
        reference.update({name: getattr(expected, name) for name in STATE})
    return frames


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('fields', GROUPS, ids=[group[0] for group in GROUPS])
def test_step(frames, fields):
    for data, actual, expected in frames:
        for name in fields:
            value, target = actual[name], getattr(expected, name)
            assert value.shape == target.shape and value.dtype == target.dtype == np.float32
            assert np.isfinite(value).all() and np.isfinite(target).all()
            truth = target.astype(np.float64)
            ratio = abs(value - truth) / (16 * np.finfo(np.float32).eps * (1 + abs(truth)))
            assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape), ratio.max())
            if name in STATE:
                static = data.fixed | (data.mass == 0)
                before = getattr(data, name)[static]
                np.testing.assert_array_equal(value[static].view(np.uint32), before.view(np.uint32))
            elif data.nenv > 1 and name not in ('error', 'relative_velocity'):
                np.testing.assert_array_equal(value[:2], 0)
                np.testing.assert_array_equal(value[:2].view(np.uint32), target[:2].view(np.uint32))
        if data.nenv == 1 and 'force' in fields:
            np.testing.assert_array_equal(actual['force'][0], [[1, 0, 0], [-1, 0, 0]])
            np.testing.assert_array_equal(actual['torque'][0], [[0, 0, -.75], [0, 0, .75]])
        if data.nenv == 7 and 'error' in fields:
            assert actual['error'][4, 4] > 0 and actual['error'][4, 5] < 0
            np.testing.assert_array_equal(actual['error'][5, 3:], 0)


@pytest.mark.simulator
def test_nki_broadcast():
    from neuron_sim.constraint.maximal.maximal_bushing import kernel as maximal_bushing

    inputs = _inputs(7)
    for name in ('local_pos', 'local_quat', 'mass', 'inertia', 'stiffness', 'damping', 'dt'):
        inputs[name] = inputs[name][-1]
    expected = numpy_ref.run(**inputs)
    with patch.object(numpy_ref, 'run', side_effect=AssertionError('device called the reference')):
        actual = maximal_bushing.run(**inputs)
    for value, target in zip(actual, expected, strict=True):
        truth = target.astype(np.float64)
        ratio = abs(value - truth) / (16 * np.finfo(np.float32).eps * (1 + abs(truth)))
        assert ratio.max() <= 1


@pytest.mark.compiled
def test_trn2_build():
    from neuron_sim.constraint.maximal.maximal_bushing import kernel as maximal_bushing

    report = maximal_bushing.build().compile()
    assert Path(report['neff']).stat().st_size > 0
    assert report['compiled_opcodes']['TENSOR_REDUCE'] >= 4
