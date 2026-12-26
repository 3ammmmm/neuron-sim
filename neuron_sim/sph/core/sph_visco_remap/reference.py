"""Transport polymer history through a supplied source-to-target map."""

import numpy as np

from neuron_sim.sph.core.sph_visco_remap.static import BINDING as BINDING
from neuron_sim.sph.core.sph_fluid_step.reference import _poly6
from neuron_sim.sph.core.sph_viscoelastic_history.reference import _check_spd, sph_viscoelastic_history


def _neighbors(pos, mass, active, smoothing_length):
    radius = np.asarray(smoothing_length, dtype=pos.dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite scalar smoothing_length')
    left, right = np.triu_indices(pos.shape[1], 1)
    enabled = active[:, left] & active[:, right]
    env, slot = np.nonzero(enabled)
    delta = pos[env, left[slot]] - pos[env, right[slot]]
    enabled[env, slot] = np.sum(delta * delta, axis=-1) < radius * radius
    env, slot = np.nonzero(enabled)
    pair = np.full((*enabled.shape, 2), -1, np.int32)
    pair[env, slot] = np.stack((left[slot], right[slot]), axis=-1)
    density, gradient = _poly6(pos, mass, active, radius, env, pair[env, slot])
    grad_i = np.zeros((*enabled.shape, 3), pos.dtype)
    grad_i[env, slot] = gradient
    return density, pair, enabled, grad_i


def sph_visco_remap(source_weight, source_mass, source_vel, source_valid, source_conformation,
                    source_history_material, target_pos, target_valid, material, smoothing_length,
                    modulus, relaxation_time, dt):
    """Use cloud-remap source_weight (E,S,T), renormalizing over surviving targets.

    Source fields are (E,S), with trailing (3,) for velocity and (3,3) for
    symmetric positive definite history. Target positions (E,T,3) set precision.
    Negative target material excludes a slot. Incompatible history contributes
    I with its mass; no incoming mass gives I, history ID -1 and zero response.
    Momentum is pre-feedback; vel includes viscoelastic-history feedback. Pair slots follow
    lexicographic target combinations, with (-1,-1) for disabled slots.
    """
    pos = np.asarray(target_pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 target_pos (E,T,3)')
    target = np.asarray(target_valid, bool)
    material = np.asarray(material)
    source = np.asarray(source_valid, bool)
    history = np.asarray(source_history_material)
    mass = np.asarray(source_mass, dtype)
    vel = np.asarray(source_vel, dtype)
    old = np.asarray(source_conformation, dtype)
    weights = np.asarray(source_weight, dtype)
    if target.shape != pos.shape[:2] or material.shape != target.shape:
        raise ValueError('expected target fields (E,T)')
    if (source.ndim != 2 or len(source) != len(pos) or mass.shape != source.shape or history.shape != source.shape
            or vel.shape != (*source.shape, 3) or old.shape != (*source.shape, 3, 3)
            or weights.shape != (*source.shape, pos.shape[1])):
        raise ValueError('inconsistent source or mapping shape')
    if material.dtype.kind != 'i' or history.dtype.kind != 'i':
        raise ValueError('expected signed material IDs')
    target = target & (material >= 0)
    if not np.isfinite(pos[target]).all() or not np.isfinite(vel[source]).all():
        raise ValueError('expected finite target positions and source velocities')
    if not np.isfinite(mass[source]).all() or np.any(mass[source] <= 0):
        raise ValueError('expected positive finite source mass')
    weights = np.where(source[:, :, None] & target[:, None, :], weights, 0)
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('expected finite nonnegative weights')
    total = weights.sum(axis=2)
    np.divide(weights, total[..., None], out=weights, where=total[..., None] > 0)
    mass = np.where(source, mass, 0)
    vel = np.where(source[..., None], vel, 0)
    missing = np.where(total == 0, mass, 0)
    share = weights * mass[..., None]
    received = share.sum(axis=1)
    momentum = share.swapaxes(1, 2) @ vel
    active = received > 0
    velocity = np.divide(momentum, received[..., None], out=np.zeros_like(momentum), where=active[..., None])

    carry = np.where(history[..., None] == material[:, None, :], share, 0)
    used = np.any(carry > 0, axis=2)
    _check_spd(old[used])
    identity = np.eye(3, dtype=dtype)
    tensors = np.where(used[..., None, None], old, identity)
    amount = carry.swapaxes(1, 2) @ tensors.reshape(*source.shape, 9)
    amount = amount.reshape(*target.shape, 3, 3) + (share - carry).sum(axis=1)[..., None, None] * identity
    initial = np.broadcast_to(identity, amount.shape).copy()
    initial[active] = amount[active] / received[active, None, None]

    density, pair, enabled, grad_i = _neighbors(pos, received, active, smoothing_length)
    step = sph_viscoelastic_history(pos, velocity, received, density, active, pair, enabled, grad_i,
                                   initial, material, material, modulus, relaxation_time, dt)
    return dict(mass=received, momentum=momentum, unallocated_mass=missing.sum(axis=1),
                unallocated_momentum=(missing[..., None] * vel).sum(axis=1), remapped_vel=velocity,
                remapped_conformation=initial, valid=active, density=density, pair=pair,
                pair_valid=enabled, grad_i=grad_i, **step)
