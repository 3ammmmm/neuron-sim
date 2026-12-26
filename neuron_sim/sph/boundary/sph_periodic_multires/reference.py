"""Minimum-image Poly6 pressure step with particle-local support."""

import numpy as np

from neuron_sim.sph.boundary.sph_periodic_multires.static import BINDING as BINDING
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather
from neuron_sim.sph.core.sph_particle_step import sph_particle_step
from neuron_sim.sph.boundary.sph_periodic_step.reference import _wrap
from neuron_sim.sph.core.sph_pressure.reference import sph_pressure


def sph_periodic_multires(pos, vel, mass, valid, origin, box_size, periodic, smoothing_length,
                          reference_density, pressure_coefficient, external_force, dt, crossings=None, *, eos='linear'):
    """Advance (E,N,3) states; pass pos, vel and signed crossings to the next call.

    Shared xyz periodic axes wrap at entry and exit to [origin, origin+box_size).
    Each i<j displacement is wrapped_i - wrapped_j, retaining the sign at half
    a box. Directed (E,N,N) kernels use r < h_i and include self once; grad
    differentiates with respect to x_i. Either support enables the unique
    pair, whose two forces follow endpoint order. count excludes self.
    Invalid or bad-mass particles keep their states and do not participate.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    mass = np.asarray(mass, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if mass.shape != pos.shape[:2] or valid.shape != mass.shape:
        raise ValueError('expected mass and valid (env, particle)')
    origin = np.asarray(origin, dtype=dtype)
    length = np.asarray(box_size, dtype=dtype)
    periodic = np.asarray(periodic, dtype=bool)
    if origin.shape != (3,) or length.shape != (3,) or periodic.shape != (3,):
        raise ValueError('expected shared xyz box vectors')
    if not np.isfinite(origin).all() or not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError('expected finite origin and positive finite box_size')
    if crossings is None:
        crossings = np.zeros(pos.shape, np.int64)
    else:
        crossings = np.asarray(crossings)
        if crossings.shape != pos.shape or crossings.dtype.kind != 'i':
            raise ValueError('expected signed integer crossings matching pos')
        crossings = crossings.astype(np.int64)

    active = valid & np.isfinite(mass) & (mass > 0)
    radius = np.where(active, np.broadcast_to(np.asarray(smoothing_length, dtype=dtype), mass.shape), 1)
    if not np.isfinite(pos[active]).all() or not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError('expected finite active positions and positive finite active smoothing lengths')
    wrapped = _wrap(pos, active, origin, length, periodic, crossings)
    nenv, size = mass.shape
    first, second = np.triu_indices(size, 1)
    ids = np.column_stack((first, second)).astype(np.int32)
    pair = np.broadcast_to(ids, (nenv, *ids.shape))
    live = active[:, first] & active[:, second]
    delta = np.zeros((*live.shape, 3), dtype=dtype)
    np.subtract(wrapped[:, first], wrapped[:, second], out=delta, where=live[..., None])
    shift = periodic & (np.abs(delta) > length / 2)
    delta -= np.where(shift, np.copysign(length, delta), 0)

    squared = np.zeros((nenv, size, size), dtype=dtype)
    squared[:, first, second] = squared[:, second, first] = np.sum(delta * delta, axis=-1)
    square = radius * radius
    neighbor = active[:, :, None] & active[:, None, :] & (squared < square[..., None])
    pair_valid = neighbor[:, first, second] | neighbor[:, second, first]
    base = np.where(neighbor, 1 - squared / square[..., None], 0)
    scale = dtype.type(315 / (64 * np.pi)) / (square * radius)
    weight = scale[..., None] * (base * base * base)
    slope = (-6 * scale / square)[..., None] * (base * base)
    grad = np.zeros((*squared.shape, 3), dtype=dtype)
    grad[:, first, second] = slope[:, first, second, None] * delta
    grad[:, second, first] = -slope[:, second, first, None] * delta

    live_mass = np.where(active, mass, 0)
    density = np.sum(np.sort(weight * live_mass[:, None, :], axis=-1), axis=-1)
    pressure = sph_pressure(density, np.asarray(reference_density, dtype=dtype),
                            np.asarray(pressure_coefficient, dtype=dtype), active, eos=eos)
    coeff = np.divide(pressure, density * density, out=np.zeros_like(density), where=active)
    difference = (coeff[:, first, None] * grad[:, first, second]
                  - coeff[:, second, None] * grad[:, second, first])
    force_i = -(live_mass[:, first] * live_mass[:, second])[..., None] * difference
    pair_force = np.stack((force_i, -force_i), axis=2)
    force, count = sph_pair_force_gather(pair, force_i, pair_valid, size)
    applied = np.broadcast_to(np.asarray(external_force, dtype=dtype), pos.shape)
    total_force = force + np.where(active[..., None], applied, 0)
    new_pos, new_vel, bad_mass = sph_particle_step(wrapped, vel, mass, total_force, 0, dt, valid)
    new_pos = _wrap(new_pos, active, origin, length, periodic, crossings)
    return dict(wrapped_pos=wrapped, pair=pair, displacement=delta, neighbor_valid=neighbor,
                pair_valid=pair_valid, weight=weight, grad=grad, density=density, pressure=pressure,
                pair_force=pair_force, force=force, count=count, total_force=total_force,
                pos=new_pos, vel=new_vel, crossings=crossings, bad_mass=bad_mass)
