"""Shared isothermal pressure and compliant volume projection on closed chambers."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_pressure.reference import _chambers
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class ConnectedChambersStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    region_volume: np.ndarray
    group_volume: np.ndarray
    pressure: np.ndarray
    target_volume: np.ndarray
    gradient: np.ndarray
    group_valid: np.ndarray


def _topology(triangles, face_region, region_group, particles, regions, groups):
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles < 0) or np.any(triangles >= particles)):
        raise ValueError('expected valid triangle indices (F,3)')
    if (face_region.shape != (len(triangles),) or face_region.dtype.kind not in 'iu'
            or np.any(face_region < 0) or np.any(face_region >= regions)):
        raise ValueError('expected one region index per face')
    if (region_group.shape != (regions,) or region_group.dtype.kind not in 'iu'
            or np.any(region_group < 0) or np.any(region_group >= groups)):
        raise ValueError('expected one group index per region')
    for region in range(regions):
        _, anchors = _chambers(triangles[face_region == region])
        if len(anchors) != 1:
            raise ValueError('each region must be one closed shell')

    exterior = np.ones(len(triangles), bool)
    owners = {}
    for index, face in enumerate(triangles.tolist()):
        pivot = face.index(min(face))
        first, second, third = face[pivot:] + face[:pivot]
        key = (first, min(second, third), max(second, third))
        if key in owners:
            other, orientation = owners[key]
            if orientation == (second < third) or orientation is None:
                raise ValueError('a shared face must have exactly two opposite windings')
            if region_group[face_region[index]] == region_group[face_region[other]]:
                exterior[[index, other]] = False
            owners[key] = other, None
        else:
            owners[key] = index, second < third
    return exterior


def _geometry(points, faces, region, exterior, anchors):
    start, middle, end = (points[:, column] for column in faces.T)
    normal = np.cross(middle - start, end - start)
    moment = np.sum((start - points[:, anchors[region]]) * normal, axis=-1)
    volume = np.zeros((len(points), len(anchors)), points.dtype)
    np.add.at(volume, (slice(None), region), moment)
    gradient = np.zeros_like(points)
    np.add.at(gradient, (slice(None), faces[exterior]), normal[:, exterior, None, :])
    return volume / 6, gradient / 6


def pbd_connected_chambers(timestep, position, velocity, acceleration, inv_mass, reference_volume,
                           coefficient, external_pressure, compliance, triangles, face_region,
                           region_group, valid, constraint_valid, iterations, face_valid=None) -> ConnectedChambersStep:
    """Advance (E,P,3) particles with mass-adjusted acceleration and (E,P) weights/masks.

    Each outward closed region lists its own triangles (F,3), including the
    reverse side of any shared wall. Integer labels (F,) and (R,) map faces
    to regions and regions to pressure groups. Reference volumes and internal
    pressures at reference (coefficient) are (E,R). Each group conserves
    Q = sum(coefficient * reference_volume), targeting Q / external_pressure.
    External pressure, compliance, enable mask and multipliers are (E,G).

    Groups project in index order. Diagnostics describe final positions;
    gradient (E,G,P,3) differentiates total volume. Disabled, empty or padded
    groups give zero diagnostics. A false optional (E,F) face_valid entry
    disables its entire group. Nonpositive signed region volumes are
    retained but suppress pressure and projection for that evaluation.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if (reference_volume.ndim != 2 or len(reference_volume) != len(position)
            or coefficient.shape != reference_volume.shape):
        raise ValueError('expected region parameters (E,R)')
    if (compliance.ndim != 2 or len(compliance) != len(position) or external_pressure.shape != compliance.shape
            or constraint_valid.shape != compliance.shape or constraint_valid.dtype != np.bool_):
        raise ValueError('expected group parameters and boolean mask (E,G)')
    if any(array.dtype != position.dtype for array in (reference_volume, coefficient, external_pressure, compliance)):
        raise TypeError('expected parameters matching particle precision')
    exterior = _topology(triangles, face_region, region_group, position.shape[1],
                         reference_volume.shape[1], compliance.shape[1])
    if face_valid is not None and (face_valid.shape != (len(position), len(triangles)) or face_valid.dtype != np.bool_):
        raise ValueError('expected boolean face validity (E,F)')
    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(compliance)
    region_volume = np.zeros_like(reference_volume)
    group_volume = np.zeros_like(compliance)
    pressure = np.zeros_like(compliance)
    target = np.zeros_like(compliance)
    gradient = np.zeros((*compliance.shape, *position.shape[1:]), position.dtype)
    group_valid = np.zeros_like(constraint_valid)
    groups = []
    for group in np.unique(region_group):
        selected = region_group[face_region] == group
        regions, first, local_region = np.unique(face_region[selected], return_index=True, return_inverse=True)
        nodes, local = np.unique(triangles[selected], return_inverse=True)
        faces = local.reshape(-1, 3)
        enabled = constraint_valid[:, group] & valid[:, nodes].all(axis=1)
        if face_valid is not None:
            enabled &= face_valid[:, selected].all(axis=1)
        env = np.flatnonzero(enabled)
        if not len(env):
            continue
        index = np.ix_(env, nodes)
        region_index = np.ix_(env, regions)
        reference, internal = reference_volume[region_index], coefficient[region_index]
        external, softness = external_pressure[env, group], compliance[env, group]
        if (any(not np.isfinite(value).all() for value in (reference, internal, external, softness))
                or np.any(reference <= 0) or np.any(internal < 0) or np.any(external <= 0) or np.any(softness < 0)):
            raise ValueError('expected positive reference volume and external pressure, nonnegative gas and compliance')
        gas = np.sum(reference * internal, axis=1)
        target[env, group] = gas / external
        geometry = faces, local_region, exterior[selected], faces[first, 0]
        groups.append((group, env, index, region_index, geometry, gas, softness / (dt * dt)))

    for sweep in range(iterations + 1):
        for group, env, index, region_index, geometry, gas, alpha in groups:
            points = projected[index]
            volumes, joint = _geometry(points, *geometry)
            total = volumes.sum(axis=1)
            active = (volumes > 0).all(axis=1)
            if sweep == iterations:
                region_volume[region_index] = volumes
                group_volume[env, group] = total
                group_valid[env, group] = active
                pressure[env[active], group] = gas[active] / total[active]
                gradient[:, group][index] = joint
                continue
            weights = inv_mass[index]
            response = np.sum(weights * np.sum(joint * joint, axis=-1), axis=1)
            change = np.zeros_like(total)
            np.divide(target[env, group] - total - alpha * multiplier[env, group], response + alpha,
                      out=change, where=active & (response > 0))
            multiplier[env, group] += change
            scale = (weights * change[:, None])[..., None]
            np.add(points, scale * joint, out=points, where=scale != 0)
            projected[index] = points
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return ConnectedChambersStep(prediction.predicted_position, projected, recovered, multiplier,
                                 region_volume, group_volume, pressure, target, gradient, group_valid)
