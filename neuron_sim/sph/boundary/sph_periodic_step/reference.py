"""Minimum-image Poly6 pressure step in an orthogonal box."""

import numpy as np

from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_pair_pressure_force.reference import sph_pair_pressure_force
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def _wrap(pos, active, origin, length, periodic, crossings):
    wrapped = pos.copy()
    for axis in np.flatnonzero(periodic):
        low, width = origin[axis], length[axis]
        high = low + width
        coord = wrapped[..., axis]
        outside = active & ((coord < low) | (coord >= high))
        distance = np.where(coord[outside] == high, width, coord[outside] - low)
        turns, offset = np.divmod(distance, width)
        value = low + offset
        coord[outside] = np.where(value >= high, low, value)
        crossings[..., axis][outside] += turns.astype(np.int64) + (value >= high)
    return wrapped


def sph_periodic_step(pos, vel, mass, valid, origin, box_size, periodic, smoothing_length,
                      reference_density, pressure_coefficient, external_force, dt, *, eos, crossings=None):
    """Wrap, evaluate pressure, then advance and wrap again in pos precision.

    origin, box_size and periodic are shared xyz vectors. On periodic axes
    active positions lie in [origin, origin+box_size); crossings (E,N,3)
    counts signed whole boxes at both wraps, starting at zero if omitted.
    Pass pos, vel and crossings from the result into the next step.

    wrapped_pos is the entry state. Each fixed i<j slot has displacement
    wrapped_i - wrapped_j corrected only beyond half a period (ties keep
    their sign), zero for inactive endpoints. pair_valid selects r<h;
    count excludes self, density includes self once. force excludes the
    applied force in newtons. dt is scalar or (E,); use eos='linear'.
    """
    pos = np.asarray(pos)
    if pos.ndim != 3 or pos.shape[-1] != 3 or pos.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    mass = np.asarray(mass, dtype=pos.dtype)
    valid = np.asarray(valid, dtype=bool)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('expected mass and valid (env, particle)')
    origin = np.asarray(origin, dtype=pos.dtype)
    length = np.asarray(box_size, dtype=pos.dtype)
    periodic = np.asarray(periodic, dtype=bool)
    if origin.shape != (3,) or length.shape != (3,) or periodic.shape != (3,):
        raise ValueError('expected origin, box_size and periodic xyz vectors')
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite origin and positive finite box_size')
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if crossings is None:
        crossings = np.zeros(pos.shape, np.int64)
    else:
        crossings = np.asarray(crossings)
        if crossings.shape != pos.shape or crossings.dtype.kind != 'i':
            raise ValueError('expected signed integer crossings matching pos')
        crossings = crossings.astype(np.int64)

    active = valid & np.isfinite(mass) & (mass > 0)
    wrapped = _wrap(pos, active, origin, length, periodic, crossings)
    nenv, size = mass.shape
    first, second = np.triu_indices(size, 1)
    ids = np.stack((first, second), axis=-1).astype(np.int32)
    pair = np.broadcast_to(ids, (nenv, *ids.shape))
    enabled = active[:, first] & active[:, second]
    delta = np.zeros((*enabled.shape, 3), dtype=pos.dtype)
    np.subtract(wrapped[:, first], wrapped[:, second], out=delta, where=enabled[..., None])
    shift = periodic & (np.abs(delta) > length / 2)
    delta -= np.where(shift, np.copysign(length, delta), 0)
    squared = np.sum(delta * delta, axis=-1)
    radius2 = radius * radius
    enabled &= squared < radius2
    env, slot = np.nonzero(enabled)
    left, right = first[slot], second[slot]
    scale = pos.dtype.type(315 / (64 * np.pi)) / (radius2 * radius)
    base = 1 - squared[env, slot] / radius2
    weight = scale * (base * base * base)
    gradient = np.zeros_like(delta)
    gradient[env, slot] = ((-6 * scale / radius2) * (base * base))[:, None] * delta[env, slot]

    rows, particles = np.nonzero(active)
    rows = np.concatenate((rows, env, env))
    particles = np.concatenate((particles, left, right))
    terms = np.concatenate((scale * mass[active], weight * mass[env, right], weight * mass[env, left]))
    order = np.argsort(terms)
    density = np.zeros_like(mass)
    np.add.at(density, (rows[order], particles[order]), terms[order])
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=pos.dtype),
                            np.asarray(pressure_coefficient, dtype=pos.dtype), active, eos=eos)
    index = (env[:, None], ids[slot])
    pair_force = np.zeros((*pair.shape, 3), dtype=pos.dtype)
    pair_force[env, slot] = sph_pair_pressure_force(
        mass[index], density[index], pressure[index], gradient[env, slot], active[index], enabled[env, slot])
    force, count = sph_pair_force_gather(pair, pair_force[:, :, 0], enabled, size)
    applied = np.broadcast_to(np.asarray(external_force, dtype=pos.dtype), pos.shape)
    total_force = force + np.where(active[..., None], applied, 0)
    new_pos, new_vel, bad_mass = sph_particle_step(wrapped, vel, mass, total_force, 0, dt, valid)
    new_pos = _wrap(new_pos, active, origin, length, periodic, crossings)
    return dict(wrapped_pos=wrapped, pair=pair, pair_valid=enabled, displacement=delta,
                density=density, pressure=pressure, grad_i=gradient, pair_force=pair_force,
                force=force, count=count, total_force=total_force, pos=new_pos, vel=new_vel,
                crossings=crossings, bad_mass=bad_mass)
