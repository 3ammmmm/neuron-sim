"""Lagrangian SPH polymer history with frozen-gradient transport."""

import numpy as np

from neuron_sim.sph.core.sph_gradient_correction.reference import correct
from neuron_sim.sph.core.sph_pair_force_gather import sph_pair_force_gather


def _flow(increment, identity):
    """Matrix exponential by Taylor expansion at norm <= 1/2 and squaring."""
    norm = np.linalg.norm(increment, ord=np.inf, axis=(-2, -1))
    levels = np.ceil(np.log2(np.maximum(1, 2 * norm))).astype(int)
    scaled = np.ldexp(increment, -levels[:, None, None])
    result = identity
    for order in range(15 if increment.dtype == np.float64 else 9, 0, -1):
        result = identity + scaled @ result / order
    for level in range(levels.max(initial=0)):
        rows = levels > level
        result[rows] = result[rows] @ result[rows]
    return result


def _check_spd(tensors):
    if not np.isfinite(tensors).all() or not np.array_equal(tensors, tensors.swapaxes(-1, -2)):
        raise ValueError('expected finite symmetric conformation')
    try:
        np.linalg.cholesky(tensors)
    except np.linalg.LinAlgError as error:
        raise ValueError('expected positive definite conformation') from error


def sph_viscoelastic_history(pos, vel, mass, density, valid, pair, pair_valid, grad_i,
                             conformation, history_material, material, modulus, relaxation_time, dt):
    """Return gradient, conformation, history_material, stress, pair_force, force and vel.

    pos, vel (E,N,3); mass, density, valid and signed material IDs (E,N).
    Each enabled pair (E,P,2) supplies grad_i = grad_first W (E,P,3).
    Gradient correction recovers L = dv/dx (zero at deficient rank). For unchanged active
    material carry SPD conformation (E,N,3,3); otherwise start from I.
    Inactive slots emit I and history ID -1. Feed both outputs to the next step.

    Split the upper-convected update into F=exp(dt L), then exact relaxation:
    C' = a F C F^T + (1-a) I, a=exp(-dt/relaxation_time). Both operations
    preserve positive definiteness. Stress is modulus * dev(C'-I), excluding
    isotropic pressure. Both parameters are scalar or (E,N); dt scalar or (E,).
    Pair force (E,P,2,3) uses the symmetric SPH stress divergence, not the
    corrected one-sided gradients. Position and neighbor updates are external.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    shape = pos.shape[:2]
    vel = np.asarray(vel, dtype=dtype)
    mass = np.asarray(mass, dtype=dtype)
    density = np.asarray(density, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    material = np.asarray(material)
    history_material = np.asarray(history_material)
    old = np.asarray(conformation, dtype=dtype)
    if vel.shape != pos.shape or old.shape != (*shape, 3, 3):
        raise ValueError('expected matching velocity and conformation fields')
    if not mass.shape == density.shape == valid.shape == material.shape == history_material.shape == shape:
        raise ValueError('expected (env, particle) fields')
    if material.dtype.kind != 'i' or history_material.dtype.kind != 'i':
        raise ValueError('expected signed material IDs')
    active = valid & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    active &= np.isfinite(pos).all(axis=-1) & np.isfinite(vel).all(axis=-1) & (material >= 0)
    step = np.asarray(dt, dtype=dtype)
    if step.shape not in ((), (len(pos),)) or not np.isfinite(step).all() or np.any(step < 0):
        raise ValueError('expected finite nonnegative scalar or per-environment dt')
    elapsed = np.broadcast_to(step.reshape(-1, 1), shape)[active]

    def parameter(value):
        field = np.asarray(value, dtype=dtype)
        if field.shape not in ((), shape):
            raise ValueError('expected scalar or per-particle material parameter')
        return np.broadcast_to(field, shape)[active]

    stiffness, tau = parameter(modulus), parameter(relaxation_time)
    if not (np.isfinite(stiffness) & (stiffness >= 0) & np.isfinite(tau) & (tau > 0)).all():
        raise ValueError('expected finite nonnegative modulus and positive relaxation time')
    pair = np.asarray(pair)
    grad_i = np.asarray(grad_i, dtype=dtype)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=active)
    gradient = correct(pos, volume, active, pair, pair_valid, grad_i, np.zeros_like(mass), vel)['vector_grad']

    identity = np.eye(3, dtype=dtype)
    carry = active & (material == history_material)
    _check_spd(old[carry])
    updated = np.broadcast_to(identity, old.shape).copy()
    updated[carry] = old[carry]
    flow = _flow(elapsed[:, None, None] * gradient[active], identity)
    transported = flow @ updated[active] @ flow.swapaxes(-1, -2)
    decay = np.exp(-elapsed / tau)[:, None, None]
    relaxed = decay * transported + (1 - decay) * identity
    updated[active] = 0.5 * (relaxed + relaxed.swapaxes(-1, -2))
    _check_spd(updated[active])
    extra = updated[active] - identity
    mean = np.trace(extra, axis1=-2, axis2=-1) / 3
    stress = np.zeros_like(updated)
    stress[active] = stiffness[:, None, None] * (extra - mean[:, None, None] * identity)

    env, slot = np.nonzero(pair_valid)
    keep = active[env[:, None], pair[env, slot]].all(axis=1) & np.isfinite(grad_i[env, slot]).all(axis=1)
    env, slot = env[keep], slot[keep]
    left, right = (env, pair[env, slot, 0]), (env, pair[env, slot, 1])
    combined = stress[left] / density[left][:, None, None]**2 + stress[right] / density[right][:, None, None]**2
    pair_force = np.zeros((*pair.shape, 3), dtype=dtype)
    pair_force[env, slot, 0] = (mass[left] * mass[right])[:, None] * (combined @ grad_i[env, slot, :, None])[..., 0]
    pair_force[env, slot, 1] = -pair_force[env, slot, 0]
    force, _ = sph_pair_force_gather(pair, pair_force[:, :, 0], pair_valid, shape[1])
    velocity = vel.copy()
    moving = active & (step.reshape(-1, 1) > 0) & np.any(force != 0, axis=-1)
    velocity[moving] += (np.broadcast_to(step.reshape(-1, 1), shape)[moving] / mass[moving])[:, None] * force[moving]
    return dict(gradient=gradient, conformation=updated, history_material=np.where(active, material, -1),
                stress=stress, pair_force=pair_force, force=force, vel=velocity)
