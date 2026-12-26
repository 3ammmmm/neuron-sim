"""Unilateral swing cone and twist interval for a maximal-coordinate pair."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class SwingTwistResult(NamedTuple):
    swing: np.ndarray
    twist: np.ndarray
    degenerate: np.ndarray
    active: np.ndarray
    no_response: np.ndarray
    impulse: np.ndarray
    omega: np.ndarray


def _coordinates(frame):
    relative = _math.quat_mul(_math.quat_inv(frame[:, 0]), frame[:, 1])
    real, first, second, axial = relative.T
    transverse = np.hypot(first, second)
    projected = np.hypot(real, axial)
    cutoff = 4 * np.finfo(frame.dtype).eps
    degenerate = projected <= cutoff
    aligned = transverse <= cutoff
    swing = 2 * np.arctan2(transverse, projected)
    swing = np.where(degenerate, np.pi, np.where(aligned, 0, swing))
    twist = 2 * np.arctan2(np.where(real < 0, -axial, axial), np.abs(real))
    twist = np.where(degenerate, 0, np.where(real == 0, np.pi, twist))

    radial = first * real - second * axial
    tangent = second * real + first * axial
    zeros = np.zeros_like(real)
    normal = np.stack((radial, tangent, zeros), axis=1)
    normal /= np.where(aligned | degenerate, 1, transverse * projected)[:, None]
    normal[aligned | degenerate] = 0
    bisector = np.stack((tangent, -radial, projected**2), axis=1)
    bisector /= np.where(degenerate, 1, projected**2)[:, None]
    bisector[degenerate] = 0
    rows = np.stack((-normal, bisector, -bisector), axis=1)
    return swing, twist, degenerate, _math.rotate(rows, frame[:, :1])


def solve(xquat, local_frame, omega, inv_inertia, cone, limits, beta, dt, valid=True,
          iterations=4, impulse=0) -> SwingTwistResult:
    """Sweep cone, lower twist, upper twist in that order, without integrating.

    Unit wxyz xquat and local_frame (nenv, 2, 4) map body to world and
    joint to body. Relative orientation is swing times local Z twist in
    (-pi, pi]. World omega and symmetric PSD inverse inertia have trailing
    shapes (2, 3) and (2, 3, 3). Zero inverse inertia prescribes motion.
    Scalar parameters broadcast per pair; limits are two ordered radians.

    Active includes equality. Row masks and nonnegative impulses have shape
    (nenv, 3). Active seeds are already in omega; stale seeds are dropped.
    At opposite Z axes twist is reported as zero and all rows unresponsive;
    at coincident axes only the cone normal is undefined. The twist rate
    uses (z0 + z1)/(1 + z0.z1), not just the component along z0.
    """
    dtype = xquat.dtype
    count = len(xquat)
    fields = (xquat, local_frame, omega, inv_inertia)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    if any(field.shape != (count, 2, *tail) for field, tail in
           zip(fields, ((4,), (4,), (3,), (3, 3)), strict=True)):
        raise ValueError('expected one pair per environment')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative iteration count')
    valid = np.broadcast_to(valid, (count,))
    if valid.dtype != np.bool_:
        raise ValueError('expected boolean valid')
    cone, beta, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), (count,)) for value in (cone, beta, dt))
    lower, upper = np.broadcast_to(np.asarray(limits, dtype=dtype), (count, 2)).T
    if np.any(valid & ((dt <= 0) | (cone < 0) | (cone > np.pi) | (lower > upper))):
        raise ValueError('expected positive dt, cone in [0, pi] and ordered limits')

    swing, twist, degenerate, rows = _coordinates(_math.quat_mul(xquat, local_frame))
    depth = np.stack((swing - cone, lower - twist, twist - upper), axis=1)
    active = valid[:, None] & (depth >= 0)
    active[:, 1:] &= ~degenerate[:, None]
    gain = np.divide(beta, dt, out=np.zeros_like(dt), where=valid)
    target = gain[:, None] * depth
    spin = np.einsum('ebij,erj->erbi', inv_inertia, rows)
    diagonal = np.sum(rows * spin.sum(axis=2), axis=-1)
    no_response = ~valid[:, None] | (diagonal <= 0)
    enabled = active & ~no_response
    mass = np.divide(1, diagonal, out=np.zeros_like(depth), where=enabled)
    seed = np.broadcast_to(np.asarray(impulse, dtype=dtype), depth.shape)
    accumulated = np.where(enabled, np.maximum(0, seed), 0)
    updated = omega.copy()
    for _ in range(iterations):
        for row in range(3):
            speed = np.sum(rows[:, row] * (updated[:, 1] - updated[:, 0]), axis=1)
            previous = accumulated[:, row]
            current = np.maximum(0, previous + mass[:, row] * (target[:, row] - speed))
            change = spin[:, row] * (current - previous)[:, None, None]
            change[:, 0] *= -1
            np.add(updated, change, out=updated, where=change != 0)
            accumulated[:, row] = current
    return SwingTwistResult(swing, twist, degenerate, active, no_response, accumulated, updated)
