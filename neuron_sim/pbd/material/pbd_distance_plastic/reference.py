"""One predicted particle substep with permanent distance deformation."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class PlasticStep(NamedTuple):
    rest_length: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    bad_env: np.ndarray


def pbd_distance_plastic(timestep, position, predicted_position, inv_mass, original_length, rest_length,
                         compression, stretch, flow_rate, min_ratio, max_ratio, compliance, endpoints,
                         valid, constraint_valid, iterations, *, reset=None, tension_only=None) -> PlasticStep:
    """Advance once; pass returned rest_length into the next call in stable edge order.

    position (substep start) and predicted_position are (E,P,3), inv_mass and
    bool valid (E,P). Shared integer endpoints (C,2) index particles. All other
    arrays are (E,C); masks are bool, floats uniformly float32 or float64.
    Optional reset restores selected lengths before flow, even if disabled.
    A tension_only cable goes slack below rest and cannot flow in compression.

    From current length R, the elastic trial interval is R*[1-compression,
    1+stretch]. Move R by min(dt*flow_rate,1) times signed distance outside
    this interval, bounded by original_length*[min_ratio,max_ratio]. The
    ratios bracket one and lengths are positive. Disabled, padded, fixed-fixed
    and coincident pairs skip flow. Even zero solver rounds commit history.
    Sequential XPBD starts each call at zero multiplier, alpha=compliance/dt².
    Fixed points ignore prediction; padding is zero. Invalid active data or
    nonfinite results set bad_env (E,), retain input history and zero dynamics.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or predicted_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape:
        raise ValueError('expected (E,P) mass and mask')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= position.shape[1])):
        raise ValueError('expected in-range integer endpoint pairs')
    shape = (len(position), len(endpoints))
    if reset is None:
        reset = np.zeros(shape, bool)
    if tension_only is None:
        tension_only = np.zeros(shape, bool)
    params = (original_length, rest_length, compression, stretch, flow_rate, min_ratio, max_ratio, compliance)
    if any(array.shape != shape for array in (*params, constraint_valid, reset, tension_only)):
        raise ValueError('expected (E,C) edge fields')
    if any(mask.dtype != np.bool_ for mask in (valid, constraint_valid, reset, tension_only)):
        raise TypeError('expected boolean masks')
    if dtype not in (np.float32, np.float64) or any(
            array.dtype != dtype for array in (predicted_position, inv_mass, *params)):
        raise TypeError('expected uniform float32 or float64')

    dynamic = valid & (inv_mass > 0)
    points = np.where(dynamic[..., None], predicted_position, np.where(valid[..., None], position, 0))
    particle_ok = np.isfinite(inv_mass) & (inv_mass >= 0) & np.isfinite(position).all(axis=2)
    bad = (valid & ~particle_ok).any(axis=1) | ~np.isfinite(points).all(axis=(1, 2))
    active = constraint_valid & valid[:, endpoints].all(axis=2)
    reference = np.where(reset, original_length, rest_length)
    original_ok = np.isfinite(original_length) & (original_length > 0)
    bad |= (reset & ~original_ok).any(axis=1)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        lower = original_length * min_ratio
        upper = original_length * max_ratio
        alpha = compliance / (dt * dt)
        edge_ok = (original_ok & (lower > 0) & (min_ratio <= 1) & (max_ratio >= 1) & np.isfinite(upper)
                   & (reference >= lower) & (reference <= upper) & (compression >= 0) & (compression <= 1)
                   & (stretch >= 0) & np.isfinite(stretch) & (flow_rate >= 0) & np.isfinite(flow_rate)
                   & (compliance >= 0) & np.isfinite(alpha))
        bad |= (active & ~edge_ok).any(axis=1)
        active &= ~bad[:, None]
        left, right = endpoints.T
        length = np.hypot.reduce(points[:, left] - points[:, right], axis=2)
        weight = inv_mass[:, left] + inv_mass[:, right]
        active &= weight > 0
        excess = length - np.clip(length, reference * (1 - compression), reference * (1 + stretch))
        flow = active & (length > 0) & (flow_rate > 0) & (~tension_only | (excess > 0))
        trial = reference + np.minimum(dt * flow_rate, 1) * excess
        reference[flow] = np.clip(trial, lower, upper)[flow]
        bad |= (active & ~(np.isfinite(length) & np.isfinite(weight) & np.isfinite(reference))).any(axis=1)

        multiplier = np.zeros_like(reference)
        for _ in range(iterations):
            for edge, (first, second) in enumerate(endpoints):
                env = np.flatnonzero(active[:, edge] & ~bad)
                delta = points[env, first] - points[env, second]
                distance = np.hypot.reduce(delta, axis=1)
                solve = distance > 0
                env = env[solve]
                scaled = alpha[env, edge]
                old = multiplier[env, edge]
                residual = distance[solve] - reference[env, edge] + scaled * old
                change = -residual / (weight[env, edge] + scaled)
                change = np.where(tension_only[env, edge], np.minimum(change, -old), change)
                multiplier[env, edge] += change
                correction = change[:, None] * (delta[solve] / distance[solve, None])
                moving = change != 0
                env = env[moving]
                correction = correction[moving]
                points[env, first] += inv_mass[env, first, None] * correction
                points[env, second] -= inv_mass[env, second, None] * correction

        velocity = pbd_velocity_recovery(dt, position, points, inv_mass, valid & ~bad[:, None])
        bad |= ~np.isfinite(points).all(axis=(1, 2)) | ~np.isfinite(velocity).all(axis=(1, 2))
        bad |= ~np.isfinite(multiplier).all(axis=1)
    fixed = valid & (inv_mass == 0)
    points[fixed] = position[fixed]
    reference[bad] = rest_length[bad]
    points[bad] = velocity[bad] = multiplier[bad] = 0
    return PlasticStep(reference, points, velocity, multiplier, bad)
