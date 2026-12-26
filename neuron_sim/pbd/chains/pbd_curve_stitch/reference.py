"""Compliant stitches between material samples on two reference polylines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math.reference import norm
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class CurveStitch(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    endpoints: np.ndarray
    weights: np.ndarray
    anchor: np.ndarray
    response: np.ndarray
    multiplier: np.ndarray
    no_response: np.ndarray


def _sample(reference, curve, coordinate):
    if curve.ndim != 1 or curve.size < 2 or curve.dtype.kind not in 'iu':
        raise ValueError('expected an ordered integer curve with at least two nodes')
    if np.any(curve < 0) or np.any(curve >= reference.shape[1]):
        raise ValueError('curve node out of range')
    lengths = norm(np.diff(reference[:, curve], axis=1))
    if not np.isfinite(lengths).all():
        raise ValueError('expected finite reference lengths')
    endpoints = np.zeros((*coordinate.shape, 2), dtype=np.intp)
    weights = np.zeros_like(endpoints, dtype=reference.dtype)
    usable = lengths.any(axis=1)
    for env in np.flatnonzero(usable):
        segments = np.flatnonzero(lengths[env])
        arc = np.zeros(segments.size + 1, dtype=reference.dtype)
        np.cumsum(lengths[env, segments], out=arc[1:])
        distance = coordinate[env] * arc[-1]
        index = np.searchsorted(arc[1:], distance, side='left')
        start = segments[index]
        endpoints[env] = curve[start[:, None] + np.arange(2)]
        fraction = (distance - arc[index]) / (arc[index + 1] - arc[index])
        weights[env, :, 0] = 1 - fraction
        weights[env, :, 1] = fraction
    return endpoints, weights, usable


def pbd_curve_stitch(timestep, position, velocity, acceleration, inv_mass, reference_position,
                     curve_a, curve_b, coordinate, compliance, valid, constraint_valid,
                     iterations, reverse=False) -> CurveStitch:
    """Sample two shared node lists at (E, C) normalized reference arc coordinates.

    Reference and particle vectors are (E, P, 3); acceleration is mass-scaled.
    Reverse samples B at 1-coordinate. Skip zero-length spans and use the
    incoming positive span at knots. A collapsed curve disables the pair.
    Endpoints and weights are (E, C, side, end); anchors are final positions.
    Disabled or padded pairs have zero diagnostics. Sweep in row order with
    vector constraint A - B and (E, C) compliance, resetting multipliers per step.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not isinstance(reverse, (bool, np.bool_)):
        raise TypeError('expected boolean reverse')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    if reference_position.shape != position.shape:
        raise ValueError('expected matching reference positions')
    shape = coordinate.shape
    if len(shape) != 2 or shape[0] != len(position) or compliance.shape != shape or constraint_valid.shape != shape:
        raise ValueError('expected (E, C) coordinates, compliance and stitch validity')
    parameters = (coordinate, compliance, reference_position)
    if constraint_valid.dtype != np.bool_ or any(arr.dtype != dtype for arr in parameters):
        raise TypeError('expected boolean validity and matching particle precision')
    sample = np.where(constraint_valid, coordinate, 0)
    if not np.isfinite(sample).all() or np.any((sample < 0) | (sample > 1)):
        raise ValueError('expected normalized arc coordinates')
    left, first, usable_a = _sample(reference_position, curve_a, sample)
    right, second, usable_b = _sample(reference_position, curve_b, 1 - sample if reverse else sample)
    endpoints = np.stack((left, right), axis=2)
    weights = np.stack((first, second), axis=2)
    batch = np.arange(len(position))[:, None, None]
    nodes = endpoints.reshape(*shape, 4)
    active = constraint_valid & (usable_a & usable_b)[:, None] & valid[batch, nodes].all(axis=-1)
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('expected finite nonnegative compliance')
    weights[~active] = 0
    endpoints[~active] = 0
    gradient = weights.reshape(*shape, 4).copy()
    gradient[..., 2:] *= -1
    for slot in range(1, 4):
        for earlier in range(slot):
            shared = nodes[..., earlier] == nodes[..., slot]
            gradient[..., earlier][shared] += gradient[..., slot][shared]
            gradient[..., slot][shared] = 0
    mobility = np.where(active[..., None], inv_mass[batch, nodes], 0) * gradient
    response = (mobility * gradient).sum(axis=-1)
    solve = response > 0
    alpha = np.zeros_like(compliance)
    alpha[solve] = compliance[solve] / (dt * dt)
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros((*shape, 3), dtype=dtype)
    for _ in range(iterations):
        for row in range(shape[1]):
            env = np.flatnonzero(solve[:, row])
            indices = nodes[env, row]
            points = projected[env[:, None], indices]
            gap = (gradient[env, row, :, None] * points).sum(axis=1)
            softness = alpha[env, row, None]
            change = -(gap + softness * multiplier[env, row]) / (response[env, row, None] + softness)
            multiplier[env, row] += change
            moving, slots = np.nonzero(mobility[env, row])
            delta = mobility[env[moving], row, slots, None] * change[moving]
            projected[env[moving], indices[moving, slots]] += delta

    anchor = (weights[..., None] * projected[batch[..., None], endpoints]).sum(axis=3)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return CurveStitch(prediction.predicted_position, projected, recovered, endpoints, weights,
                       anchor, response, multiplier, ~solve)
