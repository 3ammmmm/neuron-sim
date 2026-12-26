# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/math.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Spatial math with arbitrary leading dimensions and input floating precision."""

import numpy as np

_MINVAL = 1e-15
_BORTZ_COEF_F64 = (
    0.083333333333333384,
    0.0013888888888859755,
    3.3068783094433201e-05,
    8.2671949071520734e-07,
    2.0876900642039142e-08,
    5.2828494303844588e-10,
    1.3455485951057888e-11,
    3.1615515500778219e-13,
    1.230313397310169e-14,
)
_BORTZ_COEF_F32 = (
    0.0833333358,
    0.00138884981,
    3.32480922e-05,
    4.57548566e-07,
    4.23758962e-07,
    -2.48791736e-07,
    8.78585737e-08,
    -1.64186869e-08,
    1.26339661e-09,
)


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def safe_div(num, den):
    """Divide, replacing exactly zero denominators by mjMINVAL."""
    dtype = np.result_type(num, den)
    if dtype.kind not in "fc":
        dtype = np.dtype(np.float64)
    num, den = np.asarray(num, dtype=dtype), np.asarray(den, dtype=dtype)
    return num / np.where(den == 0, np.asarray(_MINVAL, dtype=den.dtype), den)


def matmul_unroll(left, right):
    """Matrix multiplication, including broadcast batch dimensions."""
    return left @ right


def norm(vector, axis=-1):
    """Euclidean norm; by default reduce only the final vector dimension."""
    return np.sqrt(np.sum(np.asarray(vector) ** 2, axis=axis))


def normalize_with_norm(vector, axis=-1):
    """Normalize like mju_normalize; a tiny vector becomes the first unit vector.

    Return the normalized vector and its original norm. Explicit axis=None
    treats the entire array as one vector; tuples reduce a vector subspace.
    """
    vector = np.asarray(vector)
    axes = (
        tuple(range(vector.ndim))
        if axis is None
        else ((axis % vector.ndim,) if isinstance(axis, int) else tuple(index % vector.ndim for index in axis))
    )
    length = norm(vector, axis=axis)
    expanded = length
    for index in sorted(axes):
        expanded = np.expand_dims(expanded, index)
    tiny = expanded < _MINVAL
    result = vector / np.where(tiny, np.ones_like(expanded), expanded)
    fallback = np.zeros_like(vector)
    first = tuple(0 if index in axes else slice(None) for index in range(vector.ndim))
    fallback[first] = 1
    return np.where(tiny, fallback, result), length


def normalize(vector, axis=-1):
    """Return the normalized vector (see normalize_with_norm)."""
    return normalize_with_norm(vector, axis)[0]


def rotate(vector, quat):
    """Rotate (..., 3) vectors by unit (..., 4) quaternions, in wxyz order."""
    imaginary = quat[..., 1:]
    temporary = quat[..., :1] * vector + np.cross(imaginary, vector)
    return vector + 2 * np.cross(imaginary, temporary)


def quat_inv(quat):
    """Conjugate a unit quaternion."""
    return quat * np.asarray([1, -1, -1, -1], dtype=quat.dtype)


def quat_sub(left, right):
    """Quaternion difference as a rotation vector in the right frame."""
    axis, angle = quat_to_axis_angle(quat_mul(quat_inv(right), left))
    return axis * angle[..., None]


def quat_mul(left, right):
    """Hamilton product of broadcast wxyz quaternions."""
    scalar = left[..., 0] * right[..., 0] - _dot(left[..., 1:], right[..., 1:])
    imaginary = (
        left[..., :1] * right[..., 1:] + right[..., :1] * left[..., 1:] + np.cross(left[..., 1:], right[..., 1:])
    )
    return np.concatenate((scalar[..., None], imaginary), axis=-1)


def quat_mul_axis(quat, axis):
    """Multiply a quaternion by the pure quaternion (0, axis)."""
    scalar = -_dot(quat[..., 1:], axis)
    imaginary = quat[..., :1] * axis + np.cross(quat[..., 1:], axis)
    return np.concatenate((scalar[..., None], imaginary), axis=-1)


def quat_to_mat(quat):
    """Convert wxyz quaternions to (..., 3, 3) rotation matrices."""
    outer = quat[..., :, None] * quat[..., None, :]
    row0 = np.stack(
        (
            outer[..., 0, 0] + outer[..., 1, 1] - outer[..., 2, 2] - outer[..., 3, 3],
            2 * (outer[..., 1, 2] - outer[..., 0, 3]),
            2 * (outer[..., 1, 3] + outer[..., 0, 2]),
        ),
        axis=-1,
    )
    row1 = np.stack(
        (
            2 * (outer[..., 1, 2] + outer[..., 0, 3]),
            outer[..., 0, 0] - outer[..., 1, 1] + outer[..., 2, 2] - outer[..., 3, 3],
            2 * (outer[..., 2, 3] - outer[..., 0, 1]),
        ),
        axis=-1,
    )
    row2 = np.stack(
        (
            2 * (outer[..., 1, 3] - outer[..., 0, 2]),
            2 * (outer[..., 2, 3] + outer[..., 0, 1]),
            outer[..., 0, 0] - outer[..., 1, 1] - outer[..., 2, 2] + outer[..., 3, 3],
        ),
        axis=-1,
    )
    return np.stack((row0, row1, row2), axis=-2)


def quat_to_axis_angle(quat):
    """Return a unit axis and signed angle, with the C zero-axis convention."""
    axis, sine = normalize_with_norm(quat[..., 1:])
    angle = 2 * np.arctan2(sine, quat[..., 0])
    return axis, np.where(angle > np.pi, angle - 2 * np.pi, angle)


def axis_angle_to_quat(axis, angle):
    """Convert unit axes and scalar angles to broadcast wxyz quaternions."""
    half_angle = np.asarray(angle, dtype=axis.dtype) * 0.5
    imaginary = axis * np.sin(half_angle)[..., None]
    scalar = np.broadcast_to(np.cos(half_angle), imaginary.shape[:-1])
    return np.concatenate((scalar[..., None], imaginary), axis=-1)


def quat_integrate(quat, velocity, dt):
    """Integrate local angular velocity, normalizing the input as in C."""
    axis, speed = normalize_with_norm(velocity)
    angle = np.asarray(dt, dtype=velocity.dtype) * speed
    return quat_mul(normalize(quat), axis_angle_to_quat(axis, angle))


def deriv_expmap(expmap, velocity):
    """Bortz rotation-vector derivative, reduced to the principal rotation."""
    squared = _dot(expmap, expmap)
    angle = np.sqrt(squared)
    scale = safe_div(angle - 2 * np.pi * np.floor(angle / (2 * np.pi) + 0.5), angle)
    reduced = np.where((squared > np.pi * np.pi)[..., None], expmap * scale[..., None], expmap)
    squared = _dot(reduced, reduced)
    coefficients = _BORTZ_COEF_F64 if expmap.dtype == np.float64 else _BORTZ_COEF_F32
    coefficient = np.zeros_like(squared)
    for value in reversed(coefficients):
        coefficient = value + squared * coefficient
    large = squared >= 1.75 * 1.75
    selected = squared[large]
    root = np.sqrt(selected)
    closed = np.zeros_like(squared)
    closed[large] = (1 - 0.5 * root / np.tan(0.5 * root)) / selected
    coefficient = np.where(large, closed, coefficient)
    cross = np.cross(reduced, velocity)
    return velocity + 0.5 * cross + coefficient[..., None] * np.cross(reduced, cross)


def inert_mul(inertia, motion):
    """Multiply compact (..., 10) spatial inertia by (..., 6) motion."""
    matrix = inertia[..., np.asarray([[0, 3, 4], [3, 1, 5], [4, 5, 2]])]
    position = inertia[..., 6:9]
    angular = np.einsum("...ij,...j->...i", matrix, motion[..., :3]) + np.cross(position, motion[..., 3:])
    linear = inertia[..., 9:] * motion[..., 3:] - np.cross(position, motion[..., :3])
    return np.concatenate((angular, linear), axis=-1)


def sign(value):
    """Sign in {-1, 1}, with sign(0) == 1; retain input dtype."""
    value = np.asarray(value)
    return np.where(value < 0, -np.ones_like(value), np.ones_like(value))


def transform_motion(motion, offset, rotmat):
    """Translate motion then rotate into the frame defined by rotmat columns."""
    angular = np.einsum("...ji,...j->...i", rotmat, motion[..., :3])
    linear = np.einsum("...ji,...j->...i", rotmat, motion[..., 3:] - np.cross(offset, motion[..., :3]))
    return np.concatenate((angular, linear), axis=-1)


def motion_cross(left, right):
    """Spatial motion cross product (angular, linear)."""
    angular = np.cross(left[..., :3], right[..., :3])
    linear = np.cross(left[..., 3:], right[..., :3]) + np.cross(left[..., :3], right[..., 3:])
    return np.concatenate((angular, linear), axis=-1)


def motion_cross_force(motion, force):
    """Dual spatial cross product of motion and force."""
    angular = np.cross(motion[..., :3], force[..., :3]) + np.cross(motion[..., 3:], force[..., 3:])
    linear = np.cross(motion[..., :3], force[..., 3:])
    return np.concatenate((angular, linear), axis=-1)


def orthogonals(direction):
    """Two orthogonal directions for a unit vector; zero maps to two zeros."""
    unit_y = np.asarray([0, 1, 0], dtype=direction.dtype)
    unit_z = np.asarray([0, 0, 1], dtype=direction.dtype)
    candidate = np.where(((direction[..., 1] > -0.5) & (direction[..., 1] < 0.5))[..., None], unit_y, unit_z)
    perpendicular = normalize(candidate - direction * _dot(direction, candidate)[..., None])
    perpendicular = perpendicular * np.any(direction != 0, axis=-1)[..., None]
    return perpendicular, np.cross(direction, perpendicular)


def make_frame(direction):
    """Right-handed orthonormal frame stored as rows (zero direction uses x)."""
    direction = normalize(direction)
    second, third = orthogonals(direction)
    return np.stack((direction, second, third), axis=-2)


def closest_segment_point(start, end, point):
    """Closest point on a closed segment, including zero-length segments."""
    delta = end - start
    parameter = safe_div(_dot(point - start, delta), _dot(delta, delta))
    return start + np.clip(parameter, 0, 1)[..., None] * delta


def closest_segment_point_and_dist(start, end, point):
    """Closest segment point and squared distance."""
    closest = closest_segment_point(start, end, point)
    return closest, _dot(point - closest, point - closest)


def closest_segment_to_segment_points(start_a, end_a, start_b, end_b):
    """Closest pair on two closed segments, including parallel/point segments."""
    direction_a, length_a = normalize_with_norm(end_a - start_a)
    direction_b, length_b = normalize_with_norm(end_b - start_b)
    half_a, half_b = length_a * 0.5, length_b * 0.5
    middle_a = start_a + direction_a * half_a[..., None]
    middle_b = start_b + direction_b * half_b[..., None]
    translation = middle_a - middle_b
    alignment = _dot(direction_a, direction_b)
    projection_a = _dot(direction_a, translation)
    projection_b = _dot(direction_b, translation)
    parameter_a = safe_div(-projection_a + alignment * projection_b, np.maximum(1 - alignment**2, 0))
    parameter_b = projection_b + parameter_a * alignment
    best_a = middle_a + direction_a * np.clip(parameter_a, -half_a, half_a)[..., None]
    best_b = middle_b + direction_b * np.clip(parameter_b, -half_b, half_b)[..., None]
    new_a, distance_a = closest_segment_point_and_dist(start_a, end_a, best_b)
    new_b, distance_b = closest_segment_point_and_dist(start_b, end_b, best_a)
    select = (distance_a < distance_b)[..., None]
    return np.where(select, new_a, best_a), np.where(select, best_b, new_b)
