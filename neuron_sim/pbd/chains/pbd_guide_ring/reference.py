"""Radial PBD limits at tracked crossings of moving guide planes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class GuideRing(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    segment: np.ndarray
    parameter: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    cursor: np.ndarray
    reaction: np.ndarray


def _crossing(points, center, axis, seed):
    distance = ((points - center[:, None]) * axis[:, None]).sum(axis=-1)
    slope = np.diff(distance, axis=1)
    length = np.linalg.norm(np.diff(points, axis=1), axis=-1)
    usable = abs(slope) > 16 * np.finfo(points.dtype).eps * length
    rows = np.arange(len(seed))
    edge = seed.copy()
    orientation = np.sign(slope[rows, seed])
    for _ in range(slope.shape[1]):
        key = rows, edge
        same_branch = usable[key] & (np.sign(slope[key]) == orientation)
        left = distance[key] * orientation
        right = distance[rows, edge + 1] * orientation
        hit = same_branch & (left <= 0) & (right >= 0)
        move = same_branch & ~hit & (((left > 0) & (edge > 0)) | ((right < 0) & (edge + 1 < slope.shape[1])))
        if not move.any():
            break
        edge[move] += np.where(left[move] > 0, -1, 1)
    return hit, edge[hit], -distance[key][hit] / slope[key][hit]


def pbd_guide_ring(timestep, position, velocity, acceleration, inv_mass, radius, normal, weights,
                   chains, guides, initial_segment, valid, constraint_valid, iterations) -> GuideRing:
    """Track open chains (C,K) through rings centered on weighted guides (C,G).

    Radius, initial_segment and constraint_valid are (E,C); normal (E,C,3)
    prescribes orientation for this step, weights (E,C,G) translate the center.
    Walk from the supplied edge without crossing a fold or degenerate edge.
    A vertex belongs to the arriving edge. Feed cursor back even on loss:
    it retains the last successful edge whereas missing segments report -1.
    Reaction (E,C,G,3) is force on the guides, including fixed supports.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dtype = position.dtype
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    for indices, minimum in ((chains, 2), (guides, 1)):
        if indices.ndim != 2 or indices.shape[1] < minimum or indices.dtype.kind not in 'iu':
            raise ValueError('expected chain and guide index matrices')
        if np.any(indices < 0) or np.any(indices >= position.shape[1]):
            raise ValueError('particle index out of range')
    shape = (len(position), len(chains))
    if (len(guides) != len(chains) or normal.shape != (*shape, 3) or weights.shape != (*shape, guides.shape[1])
            or any(field.shape != shape for field in (radius, initial_segment, constraint_valid))):
        raise ValueError('inconsistent ring shapes')
    if (any(field.dtype != dtype for field in (normal, weights, radius))
            or initial_segment.dtype.kind not in 'iu' or constraint_valid.dtype != np.bool_):
        raise TypeError('expected matching precision, integer segments and boolean validity')
    chains = chains.astype(np.intp, copy=False)
    guides = guides.astype(np.intp, copy=False)
    nodes = np.concatenate((chains, guides), axis=1)
    active = constraint_valid & valid[:, nodes].all(axis=-1)
    for row in np.flatnonzero(active.any(axis=0)):
        if np.unique(guides[row]).size != guides.shape[1] or np.isin(guides[row], chains[row]).any():
            raise ValueError('guide nodes must be distinct and separate from the chain')
    if np.any((initial_segment[active] < 0) | (initial_segment[active] >= chains.shape[1] - 1)):
        raise ValueError('initial segment out of range')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any(bary < 0)
            or np.any(abs(bary.sum(axis=1) - 1) > guides.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected normalized nonnegative guide weights')
    if not np.isfinite(radius[active]).all() or np.any(radius[active] < 0) or not np.isfinite(normal[active]).all():
        raise ValueError('expected finite normals and nonnegative finite radii')

    projected = prediction.predicted_position.copy()
    cursor = initial_segment.astype(np.int32)
    segment = np.full(shape, -1, np.int32)
    parameter = np.zeros(shape, dtype)
    anchor = np.zeros_like(normal)
    reaction = np.zeros((*weights.shape, 3), dtype)
    for sweep in range(iterations + 1):
        for row, (chain, guide) in enumerate(zip(chains, guides, strict=True)):
            env = np.flatnonzero(active[:, row])
            axis = normal[env, row]
            norm = np.hypot.reduce(axis, axis=1, keepdims=True)
            axis /= np.where(norm > 0, norm, 1)
            center = (weights[env, row, :, None] * projected[env[:, None], guide]).sum(axis=1)
            hit, edge, fraction = _crossing(projected[env[:, None], chain], center, axis, cursor[env, row])
            env = env[hit]
            cursor[env, row] = edge
            ends = chain[edge[:, None] + np.arange(2)]
            coeff = np.column_stack((1 - fraction, fraction))
            point = (coeff[..., None] * projected[env[:, None], ends]).sum(axis=1)
            if sweep == iterations:
                segment[env, row], parameter[env, row], anchor[env, row] = edge, fraction, point
                continue
            offset = point - center[hit]
            radial = offset - axis[hit] * (offset * axis[hit]).sum(axis=1, keepdims=True)
            distance = np.linalg.norm(radial, axis=1)
            indices = np.column_stack((ends, np.broadcast_to(guide, (len(env), len(guide)))))
            gradient = np.column_stack((-coeff, weights[env, row]))
            mobility = inv_mass[env[:, None], indices] * gradient
            response = (mobility * gradient).sum(axis=1)
            excess = distance - radius[env, row]
            solve = (excess > 0) & (response > 0)
            impulse = radial[solve] / distance[solve, None] * (excess[solve] / response[solve])[:, None]
            env = env[solve]
            reaction[env, row] += weights[env, row, :, None] * impulse[:, None]
            moving, slots = np.nonzero(mobility[solve])
            delta = mobility[solve, :, None] * impulse[:, None]
            projected[env[moving], indices[solve][moving, slots]] += delta[moving, slots]

    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return GuideRing(prediction.predicted_position, projected, recovered, segment, parameter, anchor,
                     segment >= 0, cursor, reaction / (dt * dt))
