"""Temperature-shifted parallel Maxwell branches on a shared MPM grid."""

from typing import NamedTuple

import numpy as np


class ThermoRelaxation(NamedTuple):
    shift_factor: np.ndarray
    reduced_dt: np.ndarray
    reduced_time: np.ndarray
    strain: np.ndarray
    internal_strain: np.ndarray
    second_piola: np.ndarray
    kirchhoff: np.ndarray
    dissipation: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def _shift(temperature, knots, factors, group):
    good = (np.isfinite(knots).all(axis=1) & (knots[:, 1:] > knots[:, :-1]).all(axis=1)
            & (np.isfinite(factors) & (factors > 0)).all(axis=1))
    shift = np.zeros_like(temperature)
    for index in np.flatnonzero(good):
        use = (group == index) & np.isfinite(temperature)
        points, values = knots[index], factors[index]
        current = np.clip(temperature[use], points[0], points[-1])
        upper = np.searchsorted(points, current)
        result = values[upper]
        between = current != points[upper]
        right = upper[between]
        left = right - 1
        fraction = (current[between] - points[left]) / (points[right] - points[left])
        result[between] = (1 - fraction) * values[left] + fraction * values[right]
        shift[use] = result
    return shift


def run(deformation_gradient, internal_strain, reference_volume, material, lame_lambda, shear_modulus,
        branch_modulus, relaxation_time, temperature, temperature_knots, shift_factors, dt, node_index,
        weight_gradient, particle_valid, neighbor_valid, nnode, *, reduced_time=0) -> ThermoRelaxation:
    """Hold current particle temperature and Green strain fixed for one step.

    Particle axes are (env, particle); F appends (3,3), symmetric histories
    append (branch,3,3). Material rows contain scalar Lamé parameters, one
    modulus and time per branch, and a strictly increasing temperature axis
    with positive factors. Shared rows broadcast. Interpolate factors linearly,
    clamping outside the curve. dt (scalar or per env) advances each particle's
    reduced clock by dt/a(T). Pass reduced_time and internal_strain back once.

    Dissipation (J) is the drop in V0 sum g ||E-H||² during relaxation, not
    work due to a change in F. Zero modulus freezes that branch and ignores
    its time. Invalid particles preserve both histories and emit zeros otherwise.
    Slots append a neighbor axis; spatial gradients append xyz. Only contributing
    slots require local node indices. Missing support does not freeze relaxation.
    """
    dtype = deformation_gradient.dtype
    shape = material.shape
    old = np.asarray(internal_strain, dtype=dtype)
    if old.ndim != 5 or old.shape != (*shape, old.shape[2], 3, 3):
        raise ValueError('expected (env, particle, branch, 3, 3) history')
    volume, temp, clock = (np.broadcast_to(np.asarray(field, dtype=dtype), shape)
                           for field in (reference_volume, temperature, reduced_time))
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(material),))[:, None]
    lame, shear = (np.atleast_1d(np.asarray(field, dtype=dtype)) for field in (lame_lambda, shear_modulus))
    moduli, times, knots, factors = (np.atleast_2d(np.asarray(field, dtype=dtype)) for field in
                                     (branch_modulus, relaxation_time, temperature_knots, shift_factors))
    count = max(map(len, (lame, shear, moduli, times, knots, factors)))
    if not count or not knots.shape[1] or knots.shape[1] != factors.shape[1]:
        raise ValueError('expected nonempty material tables and matching curve lengths')
    grouped = (material >= 0) & (material < count)
    group = np.where(grouped, material, 0)
    lame, shear = (np.broadcast_to(field, (count,))[group] for field in (lame, shear))
    branch, time = (np.broadcast_to(field, (count, old.shape[2]))[group] for field in (moduli, times))
    knots, factors = (np.broadcast_to(field, (count, knots.shape[1])) for field in (knots, factors))
    shift = _shift(temp, knots, factors, group)
    enabled = branch > 0
    usable = (np.isfinite(branch) & (branch >= 0)
              & (~enabled | (np.isfinite(time) & (time > 0) & np.isfinite(old).all(axis=(-2, -1)))))
    valid = (particle_valid & grouped & usable.all(axis=-1) & np.isfinite(shift) & (shift > 0)
             & np.isfinite(lame) & (lame >= 0) & np.isfinite(shear) & (shear >= 0)
             & np.isfinite(volume) & (volume > 0) & np.isfinite(clock) & (clock >= 0)
             & np.isfinite(step) & (step >= 0))
    identity = np.eye(3, dtype=dtype)
    history = old.copy()
    strain = np.zeros_like(deformation_gradient)
    stress = np.zeros_like(strain)
    kirchhoff = np.zeros_like(strain)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        first, second, third = np.moveaxis(deformation_gradient, -2, 0)
        jacobian = (first * np.cross(second, third)).sum(axis=-1)
        valid &= np.isfinite(jacobian) & (jacobian > 0)
        duration = np.divide(step, shift, out=np.zeros_like(clock), where=valid)
        updated = clock + duration
        valid &= np.isfinite(updated)
        gradient = deformation_gradient[valid]
        transpose = gradient.swapaxes(-1, -2)
        strain[valid] = (transpose @ gradient - identity) * 0.5
        trace = strain[valid].trace(axis1=-2, axis2=-1)
        stress[valid] = ((lame[valid] * trace)[:, None, None] * identity
                         + 2 * shear[valid, None, None] * strain[valid])
        loss = np.zeros_like(clock)
        for index in range(old.shape[2]):
            active = valid & enabled[..., index]
            memory = history[:, :, index]
            modulus = branch[..., index]
            moving = active & (duration > 0)
            exponent = -duration[moving] / time[..., index][moving]
            gap = strain[moving] - memory[moving]
            loss[moving] += modulus[moving] * -np.expm1(2 * exponent) * (gap * gap).sum(axis=(-2, -1))
            decay = exponent[:, None, None]
            memory[moving] = np.exp(decay) * memory[moving] - np.expm1(decay) * strain[moving]
            stress[active] += 2 * modulus[active, None, None] * (strain[active] - memory[active])
        loss[valid] *= volume[valid]
        kirchhoff[valid] = gradient @ stress[valid] @ transpose
    valid &= (np.isfinite(loss) & np.isfinite(stress).all(axis=(-2, -1))
              & np.isfinite(kirchhoff).all(axis=(-2, -1)))
    history[~valid] = old[~valid]
    updated[~valid] = clock[~valid]
    shift[~valid] = duration[~valid] = loss[~valid] = 0
    strain[~valid] = stress[~valid] = kirchhoff[~valid] = 0

    slots = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(slots)
    node = node_index[slots]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros(weight_gradient.shape, dtype=dtype)
    direction = np.asarray(weight_gradient[slots], dtype=dtype)
    traction = (kirchhoff[env, particle] @ direction[..., None])[..., 0]
    force[env, particle, slot] = -volume[env, particle, None] * traction
    grid = np.zeros((len(material), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[slots])
    return ThermoRelaxation(shift, duration, updated, strain, history, stress, kirchhoff, loss, force, grid, valid)
