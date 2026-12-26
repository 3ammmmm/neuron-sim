"""Prescribed material paths on a deforming triangle mesh."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class MaterialAnchorPath(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    face: np.ndarray
    weights: np.ndarray
    anchor: np.ndarray
    anchor_velocity: np.ndarray
    multiplier: np.ndarray
    node_force: np.ndarray
    work: np.ndarray
    no_response: np.ndarray


def _sample_path(triangles, faces, key_time, key_weights, time, rate, enabled, valid):
    env, row = np.nonzero(enabled)
    keys = key_time[env, row]
    bary = key_weights[env, row]
    clock = time[env, row]
    speed = rate[env, row]
    if (not np.isfinite(keys).all() or np.any(np.diff(keys, axis=1) <= 0)
            or not np.isfinite(clock).all() or not np.isfinite(speed).all()):
        raise ValueError('expected strictly increasing finite keys and finite time and rate')
    tol = 3 * np.finfo(time.dtype).eps
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(np.abs(bary.sum(axis=-1) - 1) > tol)):
        raise ValueError('expected barycentric endpoints')
    nodes = triangles[faces[row]]
    if np.any(np.diff(np.sort(nodes), axis=-1) == 0):
        raise ValueError('expected distinct triangle vertices')
    match = nodes[:, :-1, :, None] == nodes[:, 1:, None, :]
    incoming = bary[:, :-1, 1]
    outgoing = bary[:, 1:, 0]
    if (np.any(match.sum(axis=(-2, -1)) < 2)
            or np.any(incoming[~match.any(axis=-1)] != 0)
            or np.any(np.abs((match * incoming[..., None]).sum(axis=-2) - outgoing) > tol)):
        raise ValueError('path must join continuously across shared edges')

    interior = keys[:, 1:-1]
    segment = np.where(speed < 0, (clock[:, None] > interior).sum(axis=1),
                       (clock[:, None] >= interior).sum(axis=1))
    index = np.arange(len(row)), segment
    start = keys[index]
    duration = keys[:, 1:][index] - start
    fraction = ((clock - start) / duration).clip(0, 1)[:, None]
    left, right = bary[index].transpose(1, 0, 2)
    moving = np.where(speed < 0, (clock > keys[:, 0]) & (clock <= keys[:, -1]),
                      (clock >= keys[:, 0]) & (clock < keys[:, -1]))
    weights = (1 - fraction) * left + fraction * right
    derivative = (right - left) * (np.where(moving, speed, 0) / duration)[:, None]
    present = valid[env[:, None], nodes[index]].all(axis=1)
    active = env[present], row[present]
    face = np.full(time.shape, -1, dtype=np.intp)
    face[active] = faces[row[present], segment[present]]
    vertices = np.zeros((*time.shape, 3), dtype=np.intp)
    vertices[active] = nodes[index][present]
    barycentric = np.zeros(vertices.shape, dtype=time.dtype)
    barycentric[active] = weights[present]
    return face, vertices, barycentric, derivative[present]


def pbd_material_anchor_path(timestep, position, velocity, acceleration, inv_mass, triangles, faces,
                             key_time, key_weights, time, rate, target, target_velocity, compliance,
                             valid, constraint_valid, iterations) -> MaterialAnchorPath:
    """Advance one XPBD step using prescribed end-of-step path and target samples.

    Shared triangles (F,3) and faces (C,S) index S linear spans per path.
    key_time (E,C,S+1) bounds spans with local endpoints key_weights (E,C,S,2,3).
    time and signed rate (E,C) select the outgoing span in travel direction
    (right at rest); clamp outside the path. No closest-point sliding.
    target and target_velocity (E,C,3) are world-space boundary data.
    compliance and constraint_valid (E,C) control stiffness and release.
    Particle vectors (E,P,3) use mass-scaled acceleration. node_force sums
    loads on particles including supports. Signed work uses endpoint power
    of the prescribed target and material migration, not particle motion.
    """
    dtype = position.dtype
    step = np.asarray(timestep, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    prediction = pbd_predict(step, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    for table, limit in ((triangles, position.shape[1]), (faces, len(triangles))):
        if (table.ndim != 2 or table.dtype.kind not in 'iu' or np.any(table < 0) or np.any(table >= limit)):
            raise ValueError('invalid mesh or path index table')
    count, spans = faces.shape
    shape = (len(position), count)
    if (triangles.shape[1] != 3 or not spans or key_time.shape != (*shape, spans + 1)
            or key_weights.shape != (*shape, spans, 2, 3) or target.shape != (*shape, 3)
            or target_velocity.shape != target.shape
            or any(field.shape != shape for field in (time, rate, compliance, constraint_valid))):
        raise ValueError('invalid path dimensions')
    fields = key_time, key_weights, time, rate, target, target_velocity, compliance
    if constraint_valid.dtype != np.bool_ or any(field.dtype != dtype for field in fields):
        raise TypeError('expected boolean validity and paths in particle precision')

    face, nodes, weights, slope = _sample_path(triangles, faces, key_time, key_weights, time, rate,
                                              constraint_valid, valid)
    active = face >= 0
    if (np.any(compliance[active] < 0) or not all(np.isfinite(field[active]).all()
                                                for field in (target, target_velocity, compliance))):
        raise ValueError('expected finite target motion and finite nonnegative compliance')

    slots = np.nonzero(active)[0][:, None], nodes[active]
    mobility = np.zeros_like(weights)
    mobility[active] = weights[active] * inv_mass[slots]
    response = (mobility * weights).sum(axis=-1)
    solve = response > 0
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(target)
    for _ in range(iterations):
        for row in range(count):
            batch = np.flatnonzero(solve[:, row])
            key = batch, row
            vertices = nodes[key]
            current = (weights[key][..., None] * projected[batch[:, None], vertices]).sum(axis=1)
            alpha = compliance[key][:, None] / (step * step)
            delta = (target[key] - current - alpha * multiplier[key]) / (response[key][:, None] + alpha)
            multiplier[key] += delta
            moving, corner = np.nonzero(mobility[key])
            projected[batch[moving], vertices[moving, corner]] += mobility[key][moving, corner, None] * delta[moving]

    recovered = pbd_velocity_recovery(step, position, projected, inv_mass, valid)
    anchor = np.zeros_like(target)
    speed = np.zeros_like(target)
    coeff = weights[active][..., None]
    anchor[active] = (coeff * projected[slots]).sum(axis=1)
    migration = (slope[..., None] * projected[slots]).sum(axis=1)
    speed[active] = (coeff * recovered[slots]).sum(axis=1) + migration
    force = multiplier[active] / (step * step)
    node_force = np.zeros_like(position)
    np.add.at(node_force, slots, coeff * force[:, None])
    work = np.zeros_like(compliance)
    work[active] = step * (force * (target_velocity[active] - migration)).sum(axis=1)
    return MaterialAnchorPath(prediction.predicted_position, projected, recovered, face, weights, anchor,
                              speed, multiplier, node_force, work, ~solve)
