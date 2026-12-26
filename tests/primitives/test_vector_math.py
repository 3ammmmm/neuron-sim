# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/math_test.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Upstream non-gradient cases and independent C/closed-form batch references.

Then the tile emitters in the NKI simulator and as a trn2 compiled program against those functions.
"""

import json
from math import prod
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.support import reference as _support
from neuron_sim.primitives.vector_math import reference
from neuron_sim.primitives.vector_math import reference as math
from neuron_sim.runtime import loader
from tests.primitives.test_prim_recip import program
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.mujoco_reference import metrics

_TOLERANCES = json.loads((metrics.assets_dir() / "tolerances.json").read_text())["segments"]


def _assert_close(actual, expected, segment="kinematics", field="site_xpos"):
    actual = np.asarray(actual)
    expected = np.asarray(expected, dtype=np.float64)
    tolerance = _TOLERANCES[segment]["*"][field]
    error = np.abs(actual - expected) / (np.abs(expected) + tolerance["floor"])
    assert np.all(np.isfinite(actual))
    assert np.all(error <= tolerance[actual.dtype.name]), (np.max(error), tolerance)


def _c_call(function, width, *args):
    output = np.empty(width, dtype=np.float64)
    function(output, *(np.asarray(arg, dtype=np.float64) if np.ndim(arg) else float(arg) for arg in args))
    return output


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_orthogonals(seed, dtype):
    random = np.random.RandomState(seed)
    theta = random.random() * 2 * np.pi
    phi = np.arccos((random.random() - 0.5) * 2)
    direction = np.array([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], dtype=dtype)
    second, third = math.orthogonals(direction)
    frame = np.stack((direction, second, third))
    assert second.dtype == third.dtype == dtype
    _assert_close(frame @ frame.T, np.eye(3))
    _assert_close(np.linalg.det(frame), 1)


def _segment_reference(start_a, end_a, start_b, end_b):
    """Independent box-constrained quadratic: interior and all four edges."""
    delta_a, delta_b = end_a - start_a, end_b - start_b

    def on_segment(start, delta, point):
        squared = delta @ delta
        parameter = np.clip((point - start) @ delta / squared, 0, 1) if squared else 0
        return start + parameter * delta

    candidates = [(point, on_segment(start_b, delta_b, point)) for point in (start_a, end_a)]
    candidates += [(on_segment(start_a, delta_a, point), point) for point in (start_b, end_b)]
    matrix = np.column_stack((delta_a, -delta_b))
    parameters, _, rank, _ = np.linalg.lstsq(matrix, start_b - start_a, rcond=None)
    if rank == 2 and np.all((parameters >= 0) & (parameters <= 1)):
        candidates.append((start_a + parameters[0] * delta_a, start_b + parameters[1] * delta_b))
    return min(candidates, key=lambda pair: np.sum((pair[0] - pair[1]) ** 2))


_SEGMENT_CASES = [
    (
        [
            [0.73432405, 0.12372768, 0.20272314],
            [1.10600128, 0.88555209, 0.65209485],
            [0.85599262, 0.61736299, 0.9843583],
            [1.84270939, 0.92891793, 1.36343326],
        ],
        None,
    ),
    ([[0, 0, -1], [0, 0, 1], [-1, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0]]),
    ([[0.2, 0.2, 0], [1, 1, 0], [0.2, 0.4, 0], [1, 2, 0]], [[0.3, 0.3, 0], [0.2, 0.4, 0]]),
    ([[0, 0, -1], [0, 0, 1], [1, 0, -1], [1, 0, 1]], [[0, 0, 0], [1, 0, 0]]),
    ([[0, 0, -1], [0, 0, 1], [1, 0, 1], [1, 0, 3]], [[0, 0, 1], [1, 0, 1]]),
    ([[0, 0, -1], [0, 0, -1], [1, 0, 0.1], [1, 0, 0.1]], [[0, 0, -1], [1, 0, 0.1]]),
    ([[0, 0, -1], [0, 0, 1], [0, 0, -1], [0, 0, 1]], [[0, 0, 0], [0, 0, 0]]),
]


@pytest.mark.parametrize(
    "points,expected",
    _SEGMENT_CASES,
    ids=["general", "intersecting", "clipped", "parallel", "offset", "zero", "overlap"],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_segment_cases(points, expected, dtype):
    points = np.asarray(points, dtype=dtype)
    if expected is None:
        expected = _segment_reference(*points.astype(np.float64))
    actual = math.closest_segment_to_segment_points(*points)
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == dtype
        _assert_close(got, want, "narrowphase_capsule_capsule", "contact_pos")


@pytest.mark.parametrize("seed_a", range(10))
@pytest.mark.parametrize("seed_b", range(10))
def test_closest_segment_to_segment_points(seed_a, seed_b):
    start_a, end_a = np.random.RandomState(seed_a).randn(2, 3)
    start_b, end_b = np.random.RandomState(seed_b).randn(2, 3)
    expected = _segment_reference(start_a, end_a, start_b, end_b)
    actual = math.closest_segment_to_segment_points(start_a, end_a, start_b, end_b)
    expected_distance = np.sum((expected[0] - expected[1]) ** 2)
    distance = np.sum((actual[0] - actual[1]) ** 2)
    _assert_close(distance, expected_distance, "narrowphase_capsule_capsule", "contact_dist")


@pytest.mark.parametrize("angle", [0, 1e-3, 0.5, 1.74, 1.76, 3.0, 4.0, 7.0, 2 * np.pi])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_deriv_expmap_reference(angle, dtype):
    axis = np.array([1, 2, -2], dtype=np.float64) / 3
    expmap = (angle * axis).astype(dtype)
    velocity = np.array([0.3, -1.2, 0.7], dtype=dtype)
    expmap64 = expmap.astype(np.float64)
    rotation_angle = np.linalg.norm(expmap64)
    quat = _c_call(mujoco.mju_axisAngle2Quat, 4, axis, rotation_angle)
    if rotation_angle:
        quat = _c_call(mujoco.mju_axisAngle2Quat, 4, expmap64 / rotation_angle, rotation_angle)
    step = np.cbrt(np.finfo(np.float64).eps)
    plus, minus = quat.copy(), quat.copy()
    mujoco.mju_quatIntegrate(plus, velocity.astype(np.float64), step)
    mujoco.mju_quatIntegrate(minus, velocity.astype(np.float64), -step)
    expected = (_c_call(mujoco.mju_quat2Vel, 3, plus, 1) - _c_call(mujoco.mju_quat2Vel, 3, minus, 1)) / (2 * step)
    actual = math.deriv_expmap(expmap, velocity)
    assert actual.dtype == dtype
    _assert_close(actual, expected, "com_vel", "cdof_dot")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(), (1,), (7,), (2, 3)])
def test_quaternion_c_reference(dtype, shape):
    random = np.random.default_rng(54)
    left = random.normal(size=(*shape, 4)).astype(dtype)
    right = random.normal(size=(*shape, 4)).astype(dtype)
    left /= np.linalg.norm(left, axis=-1, keepdims=True)
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    velocity = random.normal(size=(*shape, 3)).astype(dtype)
    dt = np.asarray(random.uniform(-1, 1, size=shape), dtype=dtype)
    angle = np.asarray(random.uniform(-3, 3, size=shape), dtype=dtype)
    axis = velocity / np.linalg.norm(velocity, axis=-1, keepdims=True)
    outputs = {
        "inv": math.quat_inv(left),
        "mul": math.quat_mul(left, right),
        "axis_mul": math.quat_mul_axis(left, velocity),
        "sub": math.quat_sub(left, right),
        "mat": math.quat_to_mat(left),
        "rotate": math.rotate(velocity, left),
        "axis_quat": math.axis_angle_to_quat(axis, angle),
        "integrate": math.quat_integrate(left, velocity, dt),
    }
    axes, angles = math.quat_to_axis_angle(left)
    assert axes.dtype == angles.dtype == dtype
    for output in outputs.values():
        assert output.dtype == dtype
    for index in np.ndindex(shape):
        expected = {
            "inv": _c_call(mujoco.mju_negQuat, 4, left[index]),
            "mul": _c_call(mujoco.mju_mulQuat, 4, left[index], right[index]),
            "axis_mul": _c_call(mujoco.mju_mulQuatAxis, 4, left[index], velocity[index]),
            "sub": _c_call(mujoco.mju_subQuat, 3, left[index], right[index]),
            "mat": _c_call(mujoco.mju_quat2Mat, 9, left[index]).reshape(3, 3),
            "rotate": _c_call(mujoco.mju_rotVecQuat, 3, velocity[index], left[index]),
            "axis_quat": _c_call(mujoco.mju_axisAngle2Quat, 4, axis[index], angle[index]),
        }
        integrated = left[index].astype(np.float64).copy()
        mujoco.mju_quatIntegrate(integrated, velocity[index].astype(np.float64), float(dt[index]))
        expected["integrate"] = integrated
        for name, output in outputs.items():
            _assert_close(output[index], expected[name])
        _assert_close(axes[index] * angles[index], _c_call(mujoco.mju_quat2Vel, 3, left[index], 1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quaternion_cross_broadcast_c_reference(dtype):
    random = np.random.default_rng(92)
    quats = random.normal(size=(2, 1, 3, 4)).astype(dtype)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    other = random.normal(size=(1, 7, 1, 4)).astype(dtype)
    other /= np.linalg.norm(other, axis=-1, keepdims=True)
    velocities = random.normal(size=(1, 7, 1, 3)).astype(dtype)
    times = random.uniform(-1, 1, size=(2, 1, 3)).astype(dtype)
    outputs = (
        (math.quat_mul(quats, other), mujoco.mju_mulQuat, 4, other),
        (math.quat_sub(quats, other), mujoco.mju_subQuat, 3, other),
        (math.quat_mul_axis(quats, velocities), mujoco.mju_mulQuatAxis, 4, velocities),
        (math.rotate(velocities, quats), mujoco.mju_rotVecQuat, 3, velocities),
    )
    integrated = math.quat_integrate(quats, velocities, times)
    assert integrated.shape == (2, 7, 3, 4)
    assert integrated.dtype == dtype
    for actual, function, width, argument in outputs:
        assert actual.shape == (2, 7, 3, width)
        assert actual.dtype == dtype
        for first, second, third in np.ndindex(2, 7, 3):
            quat = quats[first, 0, third]
            value = argument[0, second, 0]
            args = (value, quat) if function is mujoco.mju_rotVecQuat else (quat, value)
            _assert_close(actual[first, second, third], _c_call(function, width, *args))
    for first, second, third in np.ndindex(2, 7, 3):
        expected = quats[first, 0, third].astype(np.float64).copy()
        mujoco.mju_quatIntegrate(expected, velocities[0, second, 0].astype(np.float64), float(times[first, 0, third]))
        _assert_close(integrated[first, second, third], expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_quaternion_zero_and_tiny(dtype):
    quats = np.asarray([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 0], [2, 0, 0, 0]], dtype=dtype)
    velocity = np.asarray([[0, 0, 0], [1e-20, -1e-20, 0]], dtype=dtype)
    for quat in quats:
        axis, angle = math.quat_to_axis_angle(quat)
        np.testing.assert_array_equal(axis, [1, 0, 0])
        _assert_close(axis * angle, _c_call(mujoco.mju_quat2Vel, 3, quat, 1))
        for speed in velocity:
            expected = quat.astype(np.float64).copy()
            mujoco.mju_quatIntegrate(expected, speed.astype(np.float64), 0.2)
            _assert_close(math.quat_integrate(quat, speed, 0.2), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_norm_and_safe_div(dtype):
    vectors = np.array([[[0, 0, 0], [3, 0, 4]], [[1e-20, 0, 0], [1, 2, 2]]], dtype=dtype)
    normalized, lengths = math.normalize_with_norm(vectors)
    _assert_close(lengths, np.linalg.norm(vectors.astype(np.float64), axis=-1))
    for index in np.ndindex(vectors.shape[:-1]):
        expected = vectors[index].astype(np.float64).copy()
        mujoco.mju_normalize3(expected)
        _assert_close(normalized[index], expected)
    _assert_close(
        math.normalize(vectors, axis=1), np.stack([_normalize_columns(item.astype(np.float64)) for item in vectors])
    )
    _assert_close(math.norm(vectors, axis=None), np.linalg.norm(vectors.astype(np.float64)))
    _assert_close(math.normalize(vectors, axis=None), vectors / np.linalg.norm(vectors))
    result = math.safe_div(np.ones(2, dtype=dtype), np.array([0, 2], dtype=dtype))
    assert result.dtype == dtype
    _assert_close(result, [1 / mujoco.mjMINVAL, 0.5])
    assert np.isfinite(math.safe_div(1, 0))
    assert math.safe_div(np.ones(3, dtype=dtype), 0.0).dtype == dtype
    assert math.safe_div(1.0, np.ones(3, dtype=dtype)).dtype == dtype
    np.testing.assert_array_equal(math.sign(np.array([-2, 0, 3], dtype=dtype)), [-1, 1, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tuple_axis_and_zero_norm(dtype):
    vectors = np.zeros((2, 3, 4), dtype=dtype)
    vectors[1, 1, 1] = 2
    normalized, lengths = math.normalize_with_norm(vectors, axis=(1, 2))
    expected = np.zeros((2, 3, 4), dtype=dtype)
    expected[0, 0, 0] = expected[1, 1, 1] = 1
    np.testing.assert_array_equal(normalized, expected)
    np.testing.assert_array_equal(lengths, [0, 2])
    np.testing.assert_array_equal(math.normalize(np.zeros((3, 4), dtype=dtype), axis=None), expected[0])
    assert normalized.dtype == lengths.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_expmap_multiaxis_broadcast(dtype):
    axis = np.asarray([1, 2, -2], dtype=dtype) / 3
    angles = np.asarray([0, 0.5, 1.74, 1.76, 3, 4, 7], dtype=dtype)
    expmap = angles[None, :, None] * axis
    velocities = np.asarray([[0.3, -1.2, 0.7], [-1, 0.1, 2]], dtype=dtype)[:, None, :]
    result = math.deriv_expmap(expmap, velocities)
    assert result.dtype == dtype
    assert result.shape == (2, 7, 3)
    for first, second in np.ndindex(2, 7):
        vector = expmap[0, second].astype(np.float64)
        velocity = velocities[first, 0].astype(np.float64)
        rotation = np.linalg.norm(vector)
        quat = _c_call(mujoco.mju_axisAngle2Quat, 4, axis.astype(np.float64), 0)
        if rotation:
            quat = _c_call(mujoco.mju_axisAngle2Quat, 4, vector / rotation, rotation)
        step = np.cbrt(np.finfo(np.float64).eps)
        plus, minus = quat.copy(), quat.copy()
        mujoco.mju_quatIntegrate(plus, velocity, step)
        mujoco.mju_quatIntegrate(minus, velocity, -step)
        expected = (_c_call(mujoco.mju_quat2Vel, 3, plus, 1) - _c_call(mujoco.mju_quat2Vel, 3, minus, 1)) / (2 * step)
        _assert_close(result[first, second], expected, "com_vel", "cdof_dot")


def _normalize_columns(matrix):
    for column in range(matrix.shape[1]):
        vector = matrix[:, column].copy()
        mujoco.mju_normalize(vector)
        matrix[:, column] = vector
    return matrix


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_spatial_math(dtype):
    random = np.random.default_rng(28)
    left = random.normal(size=(2, 1, 6)).astype(dtype)
    right = random.normal(size=(1, 7, 6)).astype(dtype)
    inertia = random.normal(size=(1, 7, 10)).astype(dtype)
    offset = random.normal(size=(2, 1, 3)).astype(dtype)
    matrix = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=dtype)
    cross_motion = math.motion_cross(left, right)
    cross_force = math.motion_cross_force(left, right)
    multiplied = math.inert_mul(inertia, left)
    transformed = math.transform_motion(left, offset, matrix)
    for first, second in np.ndindex(2, 7):
        motion, other = left[first, 0].astype(np.float64), right[0, second].astype(np.float64)
        angular = np.cross(motion[:3], other[:3])
        linear = np.cross(motion[3:], other[:3]) + np.cross(motion[:3], other[3:])
        _assert_close(cross_motion[first, second], np.r_[angular, linear])
        dual = np.r_[angular + np.cross(motion[3:], other[3:]), np.cross(motion[:3], other[3:])]
        _assert_close(cross_force[first, second], dual)
        compact = inertia[0, second].astype(np.float64)
        tensor = compact[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
        position = compact[6:9]
        skew = np.array(
            [[0, -position[2], position[1]], [position[2], 0, -position[0]], [-position[1], position[0], 0]]
        )
        spatial = np.block([[tensor, skew], [-skew, compact[9] * np.eye(3)]])
        _assert_close(multiplied[first, second], spatial @ motion)
    for index in range(2):
        expected = np.empty(6)
        mujoco.mju_transformSpatial(
            expected,
            left[index, 0].astype(np.float64),
            0,
            offset[index, 0].astype(np.float64),
            np.zeros(3),
            matrix.astype(np.float64).reshape(9),
        )
        _assert_close(transformed[index, 0], expected)
    product = math.matmul_unroll(np.broadcast_to(matrix, (2, 1, 3, 3)), np.broadcast_to(matrix, (1, 7, 3, 3)))
    _assert_close(product, np.broadcast_to(matrix.astype(np.float64) @ matrix, (2, 7, 3, 3)))
    for output in (cross_motion, cross_force, multiplied, transformed, product):
        assert output.dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multiaxis_broadcast_and_frames(dtype):
    random = np.random.default_rng(85)
    axes = random.normal(size=(2, 1, 3)).astype(dtype)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = np.linspace(-1, 1, 7, dtype=dtype)[None, :]
    quats = math.axis_angle_to_quat(axes, angles)
    assert quats.shape == (2, 7, 4)
    _assert_close(math.quat_mul(quats, math.quat_inv(quats)), np.broadcast_to([1, 0, 0, 0], (2, 7, 4)))
    vectors = random.normal(size=(1, 7, 3)).astype(dtype)
    _assert_close(math.rotate(vectors, quats), np.einsum("...ij,...j->...i", math.quat_to_mat(quats), vectors))
    frame = math.make_frame(np.concatenate((axes, np.zeros_like(axes)), axis=1))
    _assert_close(frame @ np.swapaxes(frame, -1, -2), np.broadcast_to(np.eye(3), (2, 2, 3, 3)))
    second, third = math.orthogonals(np.zeros((2, 3), dtype=dtype))
    np.testing.assert_array_equal(second, np.zeros((2, 3)))
    np.testing.assert_array_equal(third, np.zeros((2, 3)))
    start = np.array([0, 0, 0], dtype=dtype)
    end = np.array([1, 0, 0], dtype=dtype)
    points = random.normal(size=(2, 7, 3)).astype(dtype)
    closest, distance = math.closest_segment_point_and_dist(start, end, points)
    expected = np.zeros((2, 7, 3))
    expected[..., 0] = np.clip(points[..., 0], 0, 1)
    _assert_close(closest, expected)
    _assert_close(distance, np.sum((points.astype(np.float64) - expected) ** 2, axis=-1))
    pair = math.closest_segment_to_segment_points(start, end, points, points)
    _assert_close(pair[0], expected)
    _assert_close(pair[1], points)
    assert frame.dtype == closest.dtype == distance.dtype == dtype


def matrix(flat):
    return flat.reshape(*flat.shape[:-1], 3, 3)


def matvec(left, right, transpose=False):
    mat = matrix(left)
    return ((mat.swapaxes(-1, -2) if transpose else mat) @ right[..., None])[..., 0]


ALGEBRA = {
    'cross': ('vec aux', np.cross),
    'dot3': ('vec aux', lambda left, right: (left * right).sum(-1, keepdims=True)),
    'scale_add': ('vec step aux', lambda base, scalar, direction: base + scalar * direction),
    'mat_vec': ('mat vec', matvec),
    'mat_t_vec': ('mat vec', lambda mat, vec: matvec(mat, vec, True)),
    'mat_mat': ('mat other', lambda left, right: matrix(left) @ matrix(right)),
    'mat_t': ('mat', lambda mat: matrix(mat).swapaxes(-1, -2)),
    'quat_mul': ('quat second', reference.quat_mul),
    'quat_inv': ('quat', reference.quat_inv),
    'rotate': ('vec quat', reference.rotate),
    'quat_to_mat': ('quat', reference.quat_to_mat),
    'quat_mul_axis': ('quat vec', reference.quat_mul_axis),
    'quat_sub': ('quat second', reference.quat_sub),
    'axis_angle_to_quat': ('axis step', lambda axis, step: reference.axis_angle_to_quat(axis, step[..., 0])),
    'quat_integrate': ('raw vec step', lambda quat, vec, step: reference.quat_integrate(quat, vec, step[..., 0])),
    'inert_mul': ('inertia motion', reference.inert_mul),
    'motion_cross': ('motion wrench', reference.motion_cross),
    'motion_cross_force': ('motion wrench', reference.motion_cross_force),
    'transform_motion': ('motion vec mat', lambda motion, vec, mat:
                         reference.transform_motion(motion, vec, matrix(mat))),
}
WIDTHS = dict(vec=3, aux=3, step=1, mat=9, other=9, quat=4, second=4, axis=3, raw=4,
              inertia=10, motion=6, wrench=6, spd=36, rhs=6)


def values(shape):
    rng = np.random.default_rng(832)
    fields = {key: rng.normal(size=(*shape, width)).astype('f') for key, width in WIDTHS.items()}
    for key in ('quat', 'second', 'axis'):
        fields[key] /= np.linalg.norm(fields[key], axis=-1, keepdims=True)
    fields['quat'][0] = [1, 0, 0, 0]
    fields['second'][0] = [-1, 0, 0, 0]
    fields['vec'][1] = 0
    fields['raw'][1] = 0
    fields['quat'][2] = [0, 0, 1, 0]
    fields['second'][2] = [1, 0, 0, 0]
    factor = fields['spd'].reshape(*shape, 6, 6)
    fields['spd'] = (factor @ factor.swapaxes(-1, -2) + np.eye(6, dtype='f')).reshape(*shape, 36)
    return fields


def unpack(tile, keys):
    fields = {}
    start = 0
    for key in keys:
        fields[key] = tile.cols(start, WIDTHS[key])
        start += WIDTHS[key]
    return fields


def algebra(cx, name, fields):
    from neuron_sim.primitives.vector_math import kernel as _math

    args = [fields[key] for key in ALGEBRA[name][0].split()]
    return getattr(_math, 'emit_' + name)(cx, *args)


def expected(name, fields):
    keys, evaluate = ALGEBRA[name]
    args = [fields[key] for key in keys.split()]
    return evaluate(*args).reshape(*args[0].shape[:-1], -1)


def close(got, want):
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=3e-6, rtol=2e-6)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ALGEBRA)
def test_algebra(name):
    import nki

    fields = values((128, 2, 3))
    keys = ALGEBRA[name][0].split()
    data = np.concatenate([fields[key] for key in keys], axis=-1)
    kernel, _ = program(lambda cx, src: algebra(cx, name, unpack(src, keys)), data.shape)
    actual, = nki.simulate(kernel)(data)
    close(actual, expected(name, fields))


def factor_solve(cx, tile):
    from neuron_sim.primitives.vector_math import kernel as _math

    lower, inverse = _math.emit_factor6(cx, tile.cols(0, 36))
    solution = _math.emit_solve6(cx, lower, inverse, tile.cols(36, 6))
    cx.release(inverse)
    return lower, solution


def check_spd(lower, solution, fields):
    mat = fields['spd'].reshape(*solution.shape[:-1], 6, 6).astype('d')
    rhs = fields['rhs'][..., None]
    close(lower.reshape(mat.shape), np.linalg.cholesky(mat))
    close(solution, np.linalg.solve(mat, rhs)[..., 0])
    close((mat @ solution[..., None])[..., 0], rhs[..., 0])


@pytest.mark.simulator
def test_spd():
    import nki

    fields = values((128, 2, 2))
    data = np.concatenate([fields['spd'], fields['rhs']], axis=-1)
    kernel, _ = program(factor_solve, data.shape)
    check_spd(*nki.simulate(kernel)(data), fields)


@pytest.mark.simulator
def test_solve_given_factor():
    import nki

    from neuron_sim.primitives.vector_math import kernel as _math

    fields = values((128, 1, 2))
    mat = fields['spd'].reshape(128, 1, 2, 6, 6).astype('d')
    lower = np.linalg.cholesky(mat)
    inverse = 1 / np.diagonal(lower, axis1=-2, axis2=-1)
    data = np.concatenate((lower.reshape(fields['spd'].shape), inverse, fields['rhs']), axis=-1).astype('f')
    kernel, _ = program(lambda cx, src: _math.emit_solve6(cx, src.cols(0, 36), src.cols(36, 6), src.cols(42, 6)),
                        data.shape)
    solution, = nki.simulate(kernel)(data)
    close(solution, np.linalg.solve(mat, fields['rhs'][..., None])[..., 0])


def chain(cx, src):
    from neuron_sim.primitives.vector_math import kernel as _math

    quat, velocity, dt = src.cols(0, 4), src.cols(4, 3), src.cols(7)
    updated = _math.emit_quat_integrate(cx, quat, velocity, dt)
    result = _math.emit_quat_sub(cx, updated, quat)
    cx.release(updated)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_padding(nenv):
    import nki

    fields = values((256, 1, 1))
    data = np.concatenate([fields[key] for key in ('quat', 'vec', 'step')], axis=-1)
    want = reference.quat_sub(reference.quat_integrate(fields['quat'], fields['vec'], fields['step'][..., 0]),
                              fields['quat'])[:nenv]
    kernel, _ = program(chain, (128, 1, 1, 8))
    results = []
    for pad in (0., 123.):
        data[nenv:] = pad
        chunks = [nki.simulate(kernel)(data[start:start + 128])[0] for start in range(0, nenv, 128)]
        results.append(np.concatenate(chunks)[:nenv])
        close(results[-1], want)
    np.testing.assert_array_equal(*results)


def geometry(name, group, nenv=7):
    mjm = testing.model(name)
    model = loader.put_model(mjm)
    bodies = (0, model.nbody - 1, model.nbody // 2, model.nbody - 1)
    sources = testing.staged(mjm, testing.states(mjm, nenv, 311), 'mj_forward')
    state = loader.put_data(mjm, sources, model, np.float32)
    rng = np.random.default_rng(277)
    points, force, torque = rng.normal(size=(3, nenv, len(bodies), 3)).astype('f')
    vector = rng.normal(size=(nenv, model.nv)).astype('f')
    segments = [state.M[..., None], vector[..., None], state.cdof, state.subtree_com, points, force, torque]
    data = np.zeros((128 * group, sum(part.shape[1] for part in segments), 6), 'f')
    start = 0
    for part in segments:
        end = start + part.shape[1]
        data[:nenv, start:end, :part.shape[2]] = part
        start = end
    mass_product = np.zeros_like(vector, dtype='d')
    for idx, source in enumerate(sources):
        mujoco.mj_mulM(mjm, source, mass_product[idx], vector[idx].astype('d'))
    jac, _ = _support.jac(model, state, points, bodies)
    loads = _support.apply_ft(model, state, force, torque, points, bodies)
    return (model, bodies, data.reshape(128, group, -1, 6),
            (mass_product.astype('f')[..., None], jac.reshape(nenv, -1, 3), loads[..., None]))


def support_op(cx, src, model, bodies, index):
    from neuron_sim.primitives.vector_math import kernel as _math

    count = len(bodies)
    sizes = ((len(model.M_colind), 1), (model.nv, 1), (model.nv, 6), (model.nbody, 3),
             (count, 3), (count, 3), (count, 3))
    start = 0
    tiles = []
    for rows, cols in sizes:
        tiles.append(src.rows(start, rows).cols(0, cols))
        start += rows
    mass, vec, cdof, com, points, force, torque = tiles
    if index == 0:
        return _math.emit_mul_m(cx, model, mass, vec)
    if index == 1:
        return _math.emit_site_jac(cx, model, cdof, com, points, bodies)
    return _math.emit_apply_ft(cx, model, cdof, com, force, torque, points, bodies)


def check_support(name, index, actual, want):
    from tests.support.kernel_contract_checks import assert_kernel_fields

    segment, field = ('transmission', 'actuator_moment') if index == 1 else ('acceleration', 'qfrc_smooth')
    got = actual.reshape(-1, *want.shape[1:])[:len(want)]
    assert_kernel_fields(segment, name, {field: got}, {field: want})
    return got


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['pendula', 'humanoid'])
@pytest.mark.parametrize('index', range(3), ids=['mul_m', 'site_jac', 'apply_ft'])
def test_support(name, index):
    import nki

    model, bodies, data, want = geometry(name, 1)
    kernel, _ = program(lambda cx, src: support_op(cx, src, model, bodies, index), data.shape)
    actual, = nki.simulate(kernel)(data)
    close(check_support(name, index, actual, want[index]), want[index])


def combined(model, bodies, group, geometry_shape):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    src = cx.temp(1, sum(WIDTHS.values()))
    geometry_src = cx.temp(*geometry_shape)
    fields = unpack(src, WIDTHS)
    outputs = [algebra(cx, name, fields) for name in ALGEBRA]
    outputs.extend(factor_solve(cx, src.cols(fields['spd'].col, 42)))
    rotated = _math.emit_rotate(cx, fields['vec'], outputs[list(ALGEBRA).index('quat_integrate')])
    outputs.append(rotated)
    outputs.extend(support_op(cx, geometry_src, model, bodies, index) for index in range(3))
    assert cx.live == 4 * group * sum(prod(tile.shape) for tile in [src, geometry_src, *outputs])
    slots_out = tuple(tile.slot for tile in outputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    jac_slot = slots_out[-2]
    jac_shape = (128, group, len(bodies), model.nv, 3)
    cx.instructions['DMA'] += 2 + len(outputs)

    @nki.jit
    def kernel(local, geometry_input):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=local)
        nisa.dma_copy(dst=slots[1], src=geometry_input)
        _conv.execute_ops(slots, ops)
        results = []
        for index in slots_out:
            shape = jac_shape if index == jac_slot else shapes[index]
            dest = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index].reshape(shape))
            results.append(dest)
        return tuple(results)

    return cx, kernel


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_combined_padding(nenv):
    import nki

    group = (nenv + 127) // 128
    model, bodies, geo, want = geometry('pendula', group, nenv)
    fields = values((128, group, 1))
    local = np.concatenate(list(fields.values()), axis=-1)
    _, kernel = combined(model, bodies, group, geo.shape[2:])
    previous = None
    for pad in (0., 19.):
        for array in (local, geo):
            array.reshape(128 * group, *array.shape[2:])[nenv:] = pad
        offset = sum(WIDTHS.values()) - WIDTHS['rhs'] - WIDTHS['spd']
        local.reshape(128 * group, -1)[nenv:, offset:offset + 36:7] += 1.
        outputs = nki.simulate(kernel)(local, geo)
        valid = [out.reshape(128 * group, *out.shape[2:])[:nenv] for out in outputs]
        if previous is not None:
            for got, baseline in zip(valid, previous, strict=True):
                np.testing.assert_array_equal(got.view('I'), baseline.view('I'))
        for index, got in enumerate(outputs[-3:]):
            check_support('pendula', index, got, want[index])
        previous = valid


class CombinedSummary:
    """Pair pytest's actual reports by model/G so both levels fit in a short log tail."""

    def __init__(self):
        self.cases = {}

    def pytest_terminal_summary(self, terminalreporter):
        rows = {}
        for category, reports in terminalreporter.stats.items():
            for report in reports:
                if not isinstance(report, pytest.TestReport):
                    continue
                case = self.cases.get(report.nodeid)
                if case is not None and (report.when == 'call' or report.failed or report.skipped):
                    node = report.nodeid.rsplit('::', 1)[-1]
                    rows.setdefault(case, []).append(f'{node} {category.upper()}')
        if rows:
            terminalreporter.write_sep('-', 'combined numerical checks')
            for entries in rows.values():
                terminalreporter.write_line(' | '.join(entries))


@pytest.fixture(scope='session')
def combined_summary(pytestconfig):
    summary = CombinedSummary()
    if pytestconfig.getoption('verbose') >= 2:
        pytestconfig.pluginmanager.register(summary)
        pytestconfig.add_cleanup(lambda: pytestconfig.pluginmanager.unregister(summary))
    return summary


@pytest.fixture(params=[pytest.param((name, group), id=f'{name}-G{group}')
                        for name in ('pendula', 'humanoid') for group in (1, 4)])
def combined_case(request, combined_summary):
    from neuron_sim.runtime import conv as _conv

    name, group = request.param
    combined_summary.cases[request.node.nodeid] = (name, group)
    model, bodies, geo, want = geometry(name, group)
    fields = values((128, group, 1))
    local = np.concatenate(list(fields.values()), axis=-1)
    cx, kernel = combined(model, bodies, group, geo.shape[2:])
    assert cx.peak <= _conv.CAPACITY
    return kernel, (local, geo), (name, fields, want, (128, group, len(bodies), model.nv, 3))


def check_combined(actual, name, fields, want, jac_shape):
    assert len(actual) == len(ALGEBRA) + 6
    errors = []
    for opname, got in zip(ALGEBRA, actual[:len(ALGEBRA)], strict=True):
        ref = expected(opname, fields)
        close(got, ref)
        errors.append(np.max(abs(got - ref)))
    lower, solution, rotated, *dynamics = actual[len(ALGEBRA):]
    check_spd(lower, solution, fields)
    close(rotated, reference.rotate(fields['vec'], expected('quat_integrate', fields)))
    assert dynamics[1].shape == jac_shape
    for index, got in enumerate(dynamics):
        close(check_support(name, index, got, want[index]), want[index])


@pytest.mark.simulator
def test_combined_L1_nki_simulate(combined_case):
    import nki

    kernel, inputs, checks = combined_case
    check_combined(nki.simulate(kernel)(*inputs), *checks)


@pytest.mark.compiled
def test_combined_L2_compile_simulated(combined_case, tmp_path):
    kernel, inputs, checks = combined_case
    compiler = compiled.fresh()
    neff, actual = compiler.compile_trn2(kernel, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    check_combined(actual, *checks)
