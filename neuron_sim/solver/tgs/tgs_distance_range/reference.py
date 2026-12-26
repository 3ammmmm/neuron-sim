"""Fixed-count TGS distance limits for independent pairs of rigid bodies."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class DistanceRangeTrace(NamedTuple):
    anchor: np.ndarray
    distance: np.ndarray
    axis: np.ndarray
    side: np.ndarray
    active: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    total_impulse: np.ndarray


def tgs_distance_range(xpos, xquat, linear, angular, inv_mass, inv_inertia, local_anchor,
                       lower, upper, valid, timestep, substeps, iterations, beta=1, max_impulse=np.inf, *,
                       accumulated=None):
    """Solve one distance range per pair; histories insert time after the batch axes.

    COM positions, world velocities and local offsets end in (2, 3), unit
    wxyz in (2, 4), inverse masses in (2,) and world inverse inertias in
    (2, 3, 3). Inertias stay constant. Zero weights prescribe motion.
    Invalid slots retain state with zero diagnostics.

    Entry direction points from anchor 0 to 1. Side +1 pushes at/below
    lower, -1 pulls at/above upper, 0 is inactive or an active equality.
    Coincidence disables the row. Bias is target separation speed, response
    is J M^-1 J^T. Impulse is signed and capped per substep; total_impulse
    sums it over time. Poses and velocities are substep exits.

    accumulated (batch), default zero, is the impulse of each pair in the first substep that the
    velocities already contain (earlier sweeps of the same substep): the first substep's accumulator
    starts from it, so the side and the cap apply to it plus this call's changes, and impulse and
    total_impulse include it.
    """
    for count in (substeps, iterations):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError('expected positive integer counts')
    dtype = xpos.dtype
    if dtype not in (np.float32, np.float64) or xpos.shape[-2:] != (2, 3):
        raise ValueError('expected float32 or float64 pairs of COM positions')
    batch = xpos.shape[:-2]
    duration = np.asarray(timestep, dtype=dtype) / dtype.type(substeps)
    if duration.ndim or not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    valid = np.broadcast_to(valid, batch)
    lower, upper, beta, cap = (np.broadcast_to(np.asarray(value, dtype=dtype), batch)
                               for value in (lower, upper, beta, max_impulse))
    if valid.dtype != np.bool_ or np.any(valid & ~((0 <= lower) & (lower <= upper) & (cap >= 0))):
        raise ValueError('expected boolean valid, ordered nonnegative distances and nonnegative cap')
    xquat, linear, angular, inv_mass, inv_inertia, local_anchor = (
        np.broadcast_to(np.asarray(value, dtype=dtype), (*batch, 2, *tail))
        for value, tail in ((xquat, (4,)), (linear, (3,)), (angular, (3,)),
                            (inv_mass, ()), (inv_inertia, (3, 3)), (local_anchor, (3,)))
    )
    enabled = valid[..., None, None]
    total = np.zeros(batch, dtype=dtype)
    history = []
    for index in range(substeps):
        arm = _math.rotate(local_anchor, xquat)
        anchor = np.where(enabled, xpos + arm, 0)
        offset = anchor[..., 1, :] - anchor[..., 0, :]
        distance = np.linalg.norm(offset, axis=-1)
        axis = np.divide(offset, distance[..., None], out=np.zeros_like(offset), where=distance[..., None] > 0)
        equality = lower == upper
        active = (distance > 0) & ((distance <= lower) | (distance >= upper))
        side = np.where(active & ~equality, np.where(distance <= lower, 1, -1), 0).astype(np.int8)
        target = np.where(side < 0, upper, lower)
        bias = np.where(active, beta * (target - distance) / duration, 0)

        translation = np.stack((-axis, axis), axis=-2)
        rotation = np.cross(arm, translation)
        push = inv_mass[..., None] * translation
        spin = np.einsum('...ij,...j->...i', inv_inertia, rotation)
        response = np.sum(translation * push + rotation * spin, axis=(-2, -1))
        response = np.where(valid, response, 0)
        solve = active & (response > 0)
        minimum, maximum = np.where(side > 0, 0, -cap), np.where(side < 0, 0, cap)
        impulse = np.zeros_like(total)
        if accumulated is not None and not index:
            impulse[...] = np.where(valid, np.asarray(accumulated, dtype=dtype), 0)
        for _ in range(iterations):
            speed = np.sum(translation * linear + rotation * angular, axis=(-2, -1))
            correction = np.divide(bias - speed, response, out=np.zeros_like(total), where=solve)
            updated = np.where(solve, np.clip(impulse + correction, minimum, maximum), 0)
            delta = (updated - impulse)[..., None, None]
            linear = np.where(solve[..., None, None], linear + push * delta, linear)
            angular = np.where(solve[..., None, None], angular + spin * delta, angular)
            impulse = updated

        total += impulse
        xpos = np.where(enabled, xpos + duration * linear, xpos)
        direction, rate = _math.normalize_with_norm(angular)
        turn = _math.axis_angle_to_quat(direction, duration * rate)
        rotated = _math.normalize(_math.quat_mul(turn, xquat))
        xquat = np.where(enabled & (rate[..., None] > 0), rotated, xquat)
        history.append((anchor, distance, axis, side, active, bias, response, impulse, linear, angular, xpos, xquat))
    return DistanceRangeTrace(*(np.stack(field, axis=len(batch)) for field in zip(*history, strict=True)), total)
