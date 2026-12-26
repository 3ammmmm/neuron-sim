"""Directional Green strain fatigue and spatial MPM internal forces."""

from typing import NamedTuple

import numpy as np


class CyclicHistory(NamedTuple):
    previous: np.ndarray
    direction: np.ndarray
    reversal: np.ndarray
    last_amplitude: np.ndarray
    sum_squared: np.ndarray
    damage: np.ndarray


class CyclicResult(NamedTuple):
    load: np.ndarray
    turning: np.ndarray
    amplitude: np.ndarray
    history: CyclicHistory
    stiffness: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


def mpm_cyclic_material(deformation_gradient, reference_direction, reference_volume, modulus, rate,
                        node_index, weight_gradient, particle_valid, neighbor_valid, nnode,
                        history: CyclicHistory | None = None, *, residual=0) -> CyclicResult:
    """Advance one sample, passing the returned history into the next call.

    F is (env, particle, 3, 3). For a nonzero reference axis a, load is
    (|F a|² / |a|² - 1)/2. History starts at rest at zero. As in cloth
    cyclic damage, a change of motion sign closes the leg between the
    last turning point and the previous sample. Plateaus retain direction.
    Only on closure, emit the absolute leg range A, remember it, accumulate
    A² and set d = min(1, d + rate A²). At fixed new d, energy per reference
    volume is k load²/2 with k = modulus (1 - (1-residual) d), in Pa.

    Scalars broadcast to (env, particle), axes append xyz. Node indices and
    neighbor masks append slots, spatial gradients append slots and xyz.
    Scatter -V0 P F.T grad_x N to environment-local nodes. Missing neighbors
    do not freeze history. Invalid particles preserve history and otherwise
    return zeros. Real fields use F's precision; direction is int8.
    """
    dtype = deformation_gradient.dtype
    shape = particle_valid.shape

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    volume, base, rate, residual = map(field, (reference_volume, modulus, rate, residual))
    axis = np.broadcast_to(np.asarray(reference_direction, dtype=dtype), (*shape, 3))
    gradients = np.asarray(weight_gradient, dtype=dtype)
    if history is None:
        zero = np.zeros(shape, dtype=dtype)
        history = CyclicHistory(zero, np.zeros(shape, dtype=np.int8), zero, zero, zero, zero)
    previous, direction, reversal, last, total, damage = history
    valid = (particle_valid & np.isfinite(volume) & (volume > 0) & np.isfinite(base) & (base >= 0)
             & np.isfinite(rate) & (rate >= 0) & (residual >= 0) & (residual <= 1)
             & np.isfinite(previous) & np.isfinite(reversal) & np.isin(direction, (-1, 0, 1))
             & np.isfinite(last) & (last >= 0) & np.isfinite(total) & (total >= 0)
             & (damage >= 0) & (damage <= 1)
             & np.all(~neighbor_valid | np.isfinite(gradients).all(axis=-1), axis=-1))
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        deformation = deformation_gradient[valid]
        jacobian = (deformation[:, 0] * np.cross(deformation[:, 1], deformation[:, 2])).sum(axis=-1)
        norm2 = (axis[valid] ** 2).sum(axis=-1)
        mapped = (deformation @ axis[valid, :, None])[..., 0]
        length2 = (mapped ** 2).sum(axis=-1)
        usable = (np.isfinite(jacobian) & (jacobian > 0) & np.isfinite(norm2) & (norm2 > 0)
                  & np.isfinite(length2))
        valid[valid] = usable
        norm2 = norm2[usable]
        sample = (length2[usable] / norm2 - 1) * 0.5
        motion = np.sign(sample - previous[valid])
        turn = motion * direction[valid] < 0
        excursion = np.where(turn, np.abs(previous[valid] - reversal[valid]), 0)
        squared = excursion ** 2
        updated = np.minimum(1, damage[valid] + rate[valid] * squared)
        stiffness = base[valid] * (1 - (1 - residual[valid]) * updated)
        scale = stiffness * sample / norm2
        first = scale[:, None, None] * mapped[usable, :, None] * axis[valid, None, :]
        spatial = first @ deformation_gradient[valid].swapaxes(-1, -2)
        accumulated = total[valid] + squared
    finite = (np.isfinite(sample) & np.isfinite(accumulated) & np.isfinite(first).all(axis=(-2, -1))
              & np.isfinite(spatial).all(axis=(-2, -1)))
    valid[valid] = finite

    def output(values, initial=None):
        result = np.zeros((*shape, *values.shape[1:]), dtype=values.dtype) if initial is None else initial.copy()
        result[valid] = values[finite]
        return result

    load, turning, amplitude = output(sample), output(turn), output(excursion)
    state = CyclicHistory(np.where(valid, load, previous),
                          np.where(valid & (load != previous), output(motion).astype(np.int8), direction),
                          np.where(turning, previous, reversal), np.where(turning, amplitude, last),
                          output(accumulated, total), output(updated, damage))
    tau = output(spatial)
    active = valid[..., None] & neighbor_valid & np.any(gradients != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros_like(gradients)
    force[active] = -volume[env, particle, None] * (tau[env, particle] @ gradients[active, :, None])[..., 0]
    grid = np.zeros((len(valid), nnode, 3), dtype=dtype)
    np.add.at(grid, (env, node), force[active])
    return CyclicResult(load, turning, amplitude, state, output(stiffness), output(first), tau, force, grid, valid)
