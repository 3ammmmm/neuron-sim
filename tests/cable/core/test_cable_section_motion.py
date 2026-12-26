"""Analytic sections and independent world-frame momentum reconstruction, then float32 section dynamics on NKI and on the lowered trn2 program."""

from pathlib import Path
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_section_motion import reference as numpy_ref
from neuron_sim.cable.core.cable_section_motion.reference import run
from neuron_sim.cable.core.cable_twist import reference as cable_twist


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, terms=None):
    assert actual.dtype == dtype
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    scale = np.abs(expected) if terms is None else terms
    ratio = np.abs(actual.astype(float) - expected) / (1 + scale) / (16 * np.finfo(dtype).eps)
    assert ratio.max() <= 1, ratio.max()


def matrix(quat):
    result = np.empty(9)
    unit = quat.astype(float)
    mujoco.mju_quat2Mat(result, unit / np.linalg.norm(unit))
    return result.reshape(3, 3)


def rotation_vector(vector):
    angle = np.linalg.norm(vector)
    if angle == 0:
        return np.eye(3)
    axis = vector / angle
    skew = np.cross(axis, np.eye(3)).T
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


@pytest.mark.parametrize('spin,couple', [(0, 0), (3, 0), (-2, 4), (0, -8)])
def test_circular_spin(dtype, spin, couple):
    quat = np.array([[[1, 0, 0, 0]]], dtype)
    result = run(quat, [0, 0, spin], [1, 1, 2], 0.25, [[0, 0, 0], [0, 0, couple]])
    speed = spin + couple / 8
    check(result.angular_momentum, [[[0, 0, 2 * spin]]], dtype)
    check(result.next_angular_momentum, [[[0, 0, 2 * speed]]], dtype)
    check(result.next_omega, [[[0, 0, speed]]], dtype)
    check(result.next_quat, [[[np.cos(speed / 8), 0, 0, np.sin(speed / 8)]]], dtype)
    np.testing.assert_array_equal(result.gyro, 0)
    np.testing.assert_array_equal(result.reaction_torque, 0)


def test_rotated_principal_axes(dtype):
    quat = np.full((1, 1, 4), 0.5, dtype)
    result = run(quat, [1, 2, -1], [2, 3, 4], 0.125)
    check(result.world_inertia, np.diag([4, 2, 3])[None, None], dtype)
    check(result.angular_momentum, [[[4, 4, -3]]], dtype)
    check(result.gyro, [[[-2, -1, -4]]], dtype)
    np.testing.assert_array_equal(result.next_angular_momentum, result.angular_momentum)


def test_eccentric_pair(dtype):
    quat = np.array([[[1, 0, 0, 0]]], dtype)
    result = run(quat, 0, [2, 3, 4], 0.5, [[0, 1, 2], [0, -1, -3]],
                 [[-2, 0, 0], [1, 0, 0]], [[0, -3, 0], [0, 3, 0]])
    check(result.edge_torque, [[[0, 0, 8]]], dtype)
    check(result.next_omega, [[[0, 0, 1]]], dtype)
    check(result.next_quat, [[[np.cos(0.25), 0, 0, np.sin(0.25)]]], dtype)


def test_fixed_and_zero_step(dtype):
    quat = np.broadcast_to(np.array([0.5, -0.5, 0.5, -0.5], dtype), (1, 3, 4)).copy()
    omega = np.arange(9, dtype=dtype).reshape(1, 3, 3)
    torque = np.eye(3, dtype=dtype)[:, None, :]
    result = run(quat.copy(), omega.copy(), [3, 4, 5], [1, 0, 1], torque, fixed=[True, False, True])
    np.testing.assert_array_equal(result.next_quat, quat)
    np.testing.assert_array_equal(result.next_omega, omega)
    np.testing.assert_array_equal(result.next_angular_momentum, result.angular_momentum)
    check(result.reaction_torque, -np.diag([2, 0, 2])[None], dtype)
    check(result.total_reaction, [[-2, 0, -2]], dtype)


def test_opposite_twist_moments(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 1], [0, 0, 2]]], dtype)
    twist = cable_twist.run(position, np.array([[0, 1], [1, 2]]), [[1, 0, 0], [0, 1, 0]], 0, 2, 0, 1, 0)
    couples = np.zeros((1, 2, 2, 3), dtype)
    couples[:, [0, 1], [1, 0], 2] = twist.edge_torque
    quat = np.array([[[1, 0, 0, 0], [1, 0, 0, 1]]], dtype)
    result = run(quat, 0, [[1, 1, 2], [2, 2, 4]], 0.25, couples)
    check(result.edge_torque, [[[0, 0, np.pi], [0, 0, -np.pi]]], dtype)
    check(result.next_omega, [[[0, 0, np.pi / 8], [0, 0, -np.pi / 16]]], dtype)
    np.testing.assert_array_equal(result.next_angular_momentum.sum(axis=1), 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_matrix_reconstruction(dtype, nenv):
    rng = np.random.default_rng(21021)
    shape = (nenv, 4)
    quat = rng.normal(size=(*shape, 4)).astype(dtype)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    omega = rng.uniform(-1, 1, (*shape, 3)).astype(dtype)
    inertia = rng.uniform(1, 2, (4, 3)).astype(dtype)
    dt = rng.uniform(0.01, 0.3, shape).astype(dtype)
    fixed = rng.random(shape) < 0.3
    couples, arms, forces = rng.uniform(-1, 1, (3, *shape, 2, 3)).astype(dtype)
    result = run(quat, omega, inertia, dt, couples, arms, forces, fixed)
    expected = np.empty((*shape, 3, 3))
    momentum, gyro, torque, updated, speed = np.empty((5, *shape, 3))
    orientation = np.empty_like(expected)
    actual = np.empty_like(expected)
    gyro_scale, torque_scale = np.empty((2, *shape, 3))
    for index in np.ndindex(shape):
        frame = matrix(quat[index])
        diagonal = np.diag(inertia[index[1]].astype(float))
        tensor = frame @ diagonal @ frame.T
        expected[index] = tensor
        spin = omega[index].astype(float)
        momentum[index] = tensor @ spin
        gyro[index] = np.cross(spin, momentum[index])
        gyro_scale[index] = np.abs(np.cross(spin, np.eye(3)).T) @ np.abs(momentum[index])
        moments = np.cross(arms[index].astype(float), forces[index].astype(float))
        terms = np.vstack((couples[index], moments))
        torque[index] = terms.sum(axis=0)
        torque_scale[index] = np.abs(terms).sum(axis=0)
        step = 0 if fixed[index] else float(dt[index])
        updated[index] = momentum[index] + step * torque[index]
        predicted = spin + step * np.linalg.solve(tensor, torque[index] - gyro[index])
        moved = rotation_vector(step * predicted) @ frame
        orientation[index] = moved
        actual[index] = matrix(result.next_quat[index])
        speed[index] = np.linalg.solve(moved @ diagonal @ moved.T, updated[index])

    reaction = np.where(fixed[..., None], -torque, 0)
    check(result.world_inertia, expected, dtype)
    check(result.angular_momentum, momentum, dtype)
    check(result.gyro, gyro, dtype, gyro_scale)
    check(result.edge_torque, torque, dtype, torque_scale)
    check(result.reaction_torque, reaction, dtype, np.where(fixed[..., None], torque_scale, 0))
    check(result.total_reaction, reaction.sum(axis=1), dtype, np.abs(reaction).sum(axis=1))
    check(result.next_angular_momentum, updated, dtype, np.abs(momentum) + np.abs(updated - momentum))
    check(result.next_omega, speed, dtype)
    check(actual.astype(dtype), orientation, dtype)
    check(np.linalg.norm(result.next_quat, axis=-1), np.ones(shape), dtype)
    np.testing.assert_array_equal(result.next_quat[fixed], quat[fixed])
    np.testing.assert_array_equal(result.next_omega[fixed], omega[fixed])
    np.testing.assert_array_equal(result.reaction_torque[~fixed], 0)


def _inputs(nenv, case):
    rng = np.random.default_rng(121 + nenv)
    shape = (nenv, 4)
    quat = rng.standard_normal((*shape, 4), dtype=np.float32)
    omega = rng.uniform(-0.6, 0.6, (*shape, 3)).astype(np.float32)
    inertia = rng.uniform(0.8, 2, omega.shape).astype(np.float32)
    dt = rng.uniform(0.03, 0.15, shape).astype(np.float32)
    couples, arms, forces = rng.uniform(-0.5, 0.5, (3, *shape, 2, 3)).astype(np.float32)
    fixed = np.zeros(shape, bool)
    if case == 'spin':
        quat[:] = [1, 0, 0, 0]
        omega[..., :2] = 0
        omega[:, 0] = 0
        couples.fill(0)
        forces.fill(0)
    elif case == 'frame':
        quat[:, 0] = 0.5
        inertia[:, 0] = [2, 3, 4]
        omega[:, 0] = [1, 2, -1]
        forces.fill(0)
    elif case == 'supports':
        fixed[:, [0, 2]] = True
        fixed[1::2, 1] = True
        dt[:, 3] = -0.
        omega[:, 3, 0] = -0.
        arms[:, 0] = [[1, 0, 0], [0, 2, 0]]
        forces[:, 0] = [[0, 3, 0], [0, 0, 2]]
        couples[:, 0] = [[0, 1, 0], [0, 0, -1]]
    return quat, omega, inertia, dt, couples, arms, forces, fixed


def _compiled(inputs, folder):
    from neuron_sim.cable.core.cable_section_motion import kernel as motion
    from tests.support import compiled

    data = motion._pack(*inputs)
    kernel = motion.build(data.quat.shape[1])
    chunks = []
    for index, batch in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *batch, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        chunks.append(outputs)
    fields = []
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        shape = getattr(data, name).shape
        assert all(part.shape[:2] == (128, 1) for part in parts)
        fields.append(np.concatenate(parts)[:data.nenv].reshape(shape))
    return motion.CableSectionMotion(*fields)


def _check(actual, expected, inputs):
    assert actual._fields == expected._fields
    for name in expected._fields:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.dtype == want.dtype == np.float32 and got.shape == want.shape
        ref = want.astype(np.float64)
        ratio = np.abs(got - ref) / ((1 + np.abs(ref)) * (16 * np.finfo(np.float32).eps))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, ratio[worst], got[worst], want[worst])
    quat, omega, _, dt, _, _, _, fixed = inputs
    frozen = fixed | (dt == 0)
    for new, old in ((actual.next_quat, quat), (actual.next_omega, omega),
                     (actual.next_angular_momentum, actual.angular_momentum)):
        np.testing.assert_array_equal(new[frozen].view(np.uint32), old[frozen].view(np.uint32))
    np.testing.assert_array_equal(actual.reaction_torque[~fixed].view(np.uint32), 0)
    np.testing.assert_array_equal(actual.reaction_torque[fixed], -actual.edge_torque[fixed])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['spin', 'frame', 'supports', 'history'])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_motion(level, case, nenv, monkeypatch, tmp_path):
    import nki
    from neuron_sim.cable.core.cable_section_motion import kernel as motion

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    inputs = _inputs(nenv, case)
    reference = inputs
    for frame in range(2 if case == 'history' else 1):
        expected = numpy_ref.run(*reference)
        if level == 'nki':
            trace = Mock(wraps=nki.simulate)
            with monkeypatch.context() as patch:
                patch.setattr(nki, 'simulate', trace)
                patch.setattr(numpy_ref, 'run', lambda *args, **kwargs: pytest.fail('unexpected reference call'))
                actual = motion.run(*inputs)
            assert trace.call_count == (nenv + 127) // 128
        else:
            actual = _compiled(inputs, tmp_path / str(frame))
        _check(actual, expected, inputs)
        if case == 'spin':
            half = inputs[1][..., 2] * inputs[3] / 2
            np.testing.assert_allclose(actual.next_quat[..., 3], np.sin(half),
                                       rtol=0, atol=16 * np.finfo(np.float32).eps)
        elif case == 'frame':
            np.testing.assert_array_equal(actual.angular_momentum[:, 0], np.tile([4, 4, -3], (nenv, 1)))
        elif case == 'supports':
            np.testing.assert_array_equal(actual.reaction_torque[:, 0], np.tile([-4, -1, -2], (nenv, 1)))
        elif frame == 0:
            tail = (*inputs[2:4], -inputs[4], inputs[5], inputs[6] * 0, inputs[7])
            inputs = actual.next_quat, actual.next_omega, *tail
            reference = expected.next_quat, expected.next_omega, *tail
