"""Batched compliant material points sliding on ordered particle polylines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class RailSlider(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    segment: np.ndarray
    parameter: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    no_response: np.ndarray


def _dot(left, right):
    return (left * right).sum(axis=-1)


def _closest(point, vertices):
    edges = np.diff(vertices, axis=1)
    squared = _dot(edges, edges)
    usable = squared > 0
    numerator = _dot(point[:, None] - vertices[:, :-1], edges)
    raw = np.divide(numerator, squared, out=np.zeros_like(squared), where=usable)
    fraction = raw.clip(0, 1)
    anchors = ((1 - fraction[..., None]) * vertices[:, :-1] + fraction[..., None] * vertices[:, 1:])
    offsets = point[:, None] - anchors
    distance = np.where(usable, _dot(offsets, offsets), np.inf)
    last = edges.shape[1] - 1
    segment = last - distance[:, ::-1].argmin(axis=1)
    key = (np.arange(len(point)), segment)
    terminal = ((segment == usable.argmax(axis=1)) & (raw[key] <= 0)) | (
        (segment == last - usable[:, ::-1].argmax(axis=1)) & (raw[key] >= 1))
    corner = ~terminal & ((raw[key] < 0) | (raw[key] > 1))
    return usable[key], segment, fraction[key], anchors[key], edges[key], terminal, corner


def pbd_rail_slider(timestep, position, velocity, acceleration, inv_mass, weights, compliance,
                    material, rails, valid, constraint_valid, iterations) -> RailSlider:
    """Project (C,M) material nodes with (E,C,M) weights onto (C,R) rails.

    Rows commit in order. Each visit and the final readout use the globally
    nearest segment, breaking exact ties toward the higher index (outgoing
    at vertices). Skip zero-length edges without renumbering. Disabled,
    padded or fully collapsed rows have segment -1 and zero anchor/parameter.
    no_response describes final mobility. At an outside bend the whole
    vertex offset is normal to the curve; only terminal overshoot is hard.
    multiplier accumulates normal increments per step; reaction (E,C,R,3)
    is force on each rail node including stops and fixed supports.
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
    for indices, minimum in ((material, 1), (rails, 2)):
        if indices.ndim != 2 or indices.shape[1] < minimum or indices.dtype.kind not in 'iu':
            raise ValueError('expected material and rail index matrices')
        if np.any(indices < 0) or np.any(indices >= position.shape[1]):
            raise ValueError('particle index out of range')
    shape = (len(position), len(rails))
    if (len(material) != len(rails) or weights.shape != (*shape, material.shape[1])
            or compliance.shape != shape or constraint_valid.shape != shape):
        raise ValueError('inconsistent constraint shapes')
    if weights.dtype != dtype or compliance.dtype != dtype or constraint_valid.dtype != np.bool_:
        raise TypeError('expected particle precision parameters and boolean validity')
    material = material.astype(np.intp, copy=False)
    rails = rails.astype(np.intp, copy=False)
    nodes = np.concatenate((material, rails), axis=1)
    active = constraint_valid & valid[:, nodes].all(axis=-1)
    for row in np.flatnonzero(active.any(axis=0)):
        if np.unique(material[row]).size != material.shape[1] or np.isin(material[row], rails[row]).any():
            raise ValueError('material particles must be distinct and separate from their rail')
    bary = weights[active]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(abs(bary.sum(axis=1) - 1) > material.shape[1] * np.finfo(dtype).eps)):
        raise ValueError('expected normalized nonnegative material weights')
    if not np.isfinite(compliance[active]).all() or np.any(compliance[active] < 0):
        raise ValueError('invalid compliance')

    projected = prediction.predicted_position.copy()
    segment = np.full(shape, -1, np.int32)
    parameter = np.zeros(shape, dtype)
    anchor = np.zeros((*shape, 3), dtype)
    multiplier = np.zeros_like(anchor)
    reaction = np.zeros((*shape, rails.shape[1], 3), dtype)
    no_response = np.ones(shape, bool)
    for sweep in range(iterations + 1):
        for row, (source, rail) in enumerate(zip(material, rails, strict=True)):
            env = np.flatnonzero(active[:, row])
            point = (weights[env, row, :, None] * projected[env[:, None], source]).sum(axis=1)
            exists, edge, fraction, target, axis, stop, bend = _closest(point, projected[env[:, None], rail])
            ends = edge[:, None] + np.arange(2)
            indices = np.concatenate((np.broadcast_to(source, (len(env), len(source))), rail[ends]), axis=1)
            gradient = np.column_stack((weights[env, row], fraction - 1, -fraction))
            mobility = inv_mass[env[:, None], indices] * gradient
            response = _dot(mobility, gradient)
            solve = exists & (response > 0)
            if sweep == iterations:
                key = (env[exists], row)
                segment[key], parameter[key], anchor[key] = edge[exists], fraction[exists], target[exists]
                no_response[env, row] = ~solve
                continue
            env = env[solve]
            tangent = axis[solve]
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            tangent[bend[solve]] = 0
            offset = point[solve] - target[solve]
            alpha = compliance[env, row, None] / (dt * dt)
            mass = response[solve, None]
            residual = offset + alpha * multiplier[env, row]
            normal = residual - _dot(residual, tangent)[:, None] * tangent
            change = -normal / (mass + alpha)
            multiplier[env, row] += change
            overshoot = np.where(stop[solve], _dot(offset, tangent), 0)
            change -= tangent * overshoot[:, None] / mass
            reaction[env[:, None], row, ends[solve]] += gradient[solve, -2:, None] * change[:, None]
            moving, slots = np.nonzero(mobility[solve])
            delta = mobility[solve, :, None] * change[:, None]
            projected[env[moving], indices[solve][moving, slots]] += delta[moving, slots]

    velocity = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return RailSlider(prediction.predicted_position, projected, velocity, segment, parameter, anchor,
                      multiplier, reaction / (dt * dt), no_response)
