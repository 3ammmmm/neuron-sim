"""Elastic wave transit estimate and bounded explicit tetrahedral substeps."""

from typing import NamedTuple

import numpy as np


class FemStableStep(NamedTuple):
    length: np.ndarray
    wave_speed: np.ndarray
    element_dt: np.ndarray
    degenerate: np.ndarray
    invalid_material: np.ndarray
    stable_dt: np.ndarray
    limiting_element: np.ndarray
    substeps: np.ndarray
    substep_dt: np.ndarray
    actual_dt: np.ndarray
    no_active: np.ndarray
    insufficient_budget: np.ndarray
    safe: np.ndarray


def _minimum_height(vertices):
    first, second, third = np.moveaxis(vertices[:, 1:] - vertices[:, :1], 1, 0)
    normals = np.stack((
        np.cross(first, second), np.cross(second, third), np.cross(third, first),
        np.cross(second - first, third - first),
    ), axis=1)
    volume6 = np.abs(np.sum(third * normals[:, 0], axis=-1))
    area2 = np.linalg.norm(normals, axis=-1).max(axis=1)
    return np.divide(volume6, area2, out=np.zeros_like(volume6), where=area2 > 0)


def fem_stable_step(
    position, tets, density, lame_lambda, lame_mu, active, dt, max_substeps, safety=1.0,
) -> FemStableStep:
    """Plan equal substeps for each environment without advancing nodes.

    position is (env, node, 3); active and materials broadcast to (env, tet),
    dt to (env,). The first five outputs are per element, the rest per env.
    Use safety * minimum altitude / longitudinal speed. Require positive
    density, shear and bulk moduli. Inactive entries are zero/False.
    An empty or invalid active set blocks the whole environment (zero times,
    index -1); ties otherwise select the first minimum. If capped, advance
    only max_substeps * stable_dt. safe refers to the full requested dt.
    """
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= position.shape[1]):
        raise IndexError('tetrahedron node index out of bounds')
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer)):
        raise ValueError('expected an integer substep budget')
    max_substeps = int(max_substeps)
    if not 1 <= max_substeps <= 2 ** (np.finfo(dtype).nmant + 1):
        raise ValueError('expected a positive budget with exactly representable counts')
    nenv = len(position)
    shape = (nenv, len(tets))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    safety = np.asarray(safety, dtype=dtype)
    if safety.ndim or not 0 < safety <= 1 or not np.all(np.isfinite(dt) & (dt >= 0)):
        raise ValueError('expected safety in (0, 1] and finite nonnegative dt')

    env, elem = np.nonzero(active)
    density, lame_lambda, lame_mu = (
        np.broadcast_to(np.asarray(value, dtype=dtype), shape)[active] for value in (density, lame_lambda, lame_mu)
    )
    length = np.zeros(shape, dtype=dtype)
    wave_speed = np.zeros_like(length)
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        length[active] = _minimum_height(position[env[:, None], tets[elem]])
        bulk = lame_lambda + 2 * lame_mu / 3
        valid = (density > 0) & (lame_mu > 0) & (bulk > 0)
        speed = np.sqrt((lame_lambda + 2 * lame_mu) / density)
        wave_speed[active] = np.where(valid & np.isfinite(speed), speed, 0)
    degenerate = active & ~((length > 0) & np.isfinite(length))
    length[degenerate] = 0
    invalid_material = active & (wave_speed == 0)
    element_dt = np.zeros_like(length)
    usable = active & ~degenerate & ~invalid_material
    np.divide(safety * length, wave_speed, out=element_dt, where=usable)
    if np.any(usable & ((element_dt <= 0) | ~np.isfinite(element_dt))):
        raise FloatingPointError('unrepresentable element step')

    no_active = ~active.any(axis=1)
    ready = ~no_active & ~(degenerate | invalid_material).any(axis=1)
    limiting_element = np.full(nenv, -1, dtype=np.int64)
    stable_dt = np.zeros(nenv, dtype=dtype)
    if ready.any():
        candidates = np.where(active[ready], element_dt[ready], np.inf)
        limiting_element[ready] = candidates.argmin(axis=1)
        stable_dt[ready] = candidates.min(axis=1)

    moving = ready & (dt > 0)
    with np.errstate(over='ignore'):
        ratio = np.divide(dt, stable_dt, out=np.zeros_like(dt), where=moving)
        count = np.clip(np.ceil(ratio), moving, max_substeps)
        capacity = count * stable_dt
    short = moving & (dt > capacity)
    insufficient_budget = short & (count == max_substeps)
    count[short & ~insufficient_budget] += 1
    substeps = count.astype(np.int64)
    actual_dt = np.where(ready, dt, 0)
    actual_dt[insufficient_budget] = capacity[insufficient_budget]
    substep_dt = np.zeros_like(stable_dt)
    np.divide(actual_dt, count, out=substep_dt, where=moving)
    np.minimum(substep_dt, stable_dt, out=substep_dt)
    substep_dt[insufficient_budget] = stable_dt[insufficient_budget]
    return FemStableStep(
        length, wave_speed, element_dt, degenerate, invalid_material, stable_dt, limiting_element,
        substeps, substep_dt, actual_dt, no_active, insufficient_budget, ready & ~insufficient_budget,
    )
