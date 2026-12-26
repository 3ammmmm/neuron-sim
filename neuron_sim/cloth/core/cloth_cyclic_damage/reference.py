"""Reversal-driven fatigue of orthotropic membrane triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class CyclicHistory(NamedTuple):
    previous: np.ndarray
    direction: np.ndarray
    reversal: np.ndarray
    damage: np.ndarray


class ClothCyclicDamage(NamedTuple):
    strain: np.ndarray
    history: CyclicHistory
    stiffness: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    valid: np.ndarray


def cloth_cyclic_damage(
    reference: np.ndarray, current: np.ndarray, faces: np.ndarray, warp, weft, shear,
    rate, history: CyclicHistory | None = None, *, residual=0, reset=False,
) -> ClothCyclicDamage:
    """Advance one sample on UVs (V,2) or (T,3,2), positions (E,V,3), faces (T,3).

    Base moduli and boolean reset broadcast to (E,T); rate and residual
    fraction to (E,T,3), ordered like strain and history: Euu, Evv, 2Euv.
    Pass history back unchanged. Missing or reset history starts at zero
    before sampling. First motion sets direction; equal samples hold it.
    On a nonzero increment opposite to the last motion (including unloading),
    the previous sample closes an excursion from the last reversal or zero.
    Add rate * excursion² to damage, capped at one, once per closed leg.
    Stiffness is base * (1 - damage * (1 - residual)). Forces differentiate
    the quadratic membrane energy at fixed updated history, in face order.

    Zero UV edges or angle sine <= eps freeze history after reset and give
    zero response. A collapsed current triangle still supplies a sample.
    """
    if current.ndim != 3 or current.shape[-1] != 3:
        raise ValueError('expected positions (env, vertex, 3)')
    dtype = current.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= current.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (current.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')

    shape = (len(current), len(faces))
    modes = (*shape, 3)
    reset = np.broadcast_to(reset, shape)[..., None]
    if reset.dtype != np.bool_:
        raise TypeError('expected boolean reset')
    base = np.stack([np.broadcast_to(np.asarray(value, dtype=dtype), shape)
                     for value in (warp, weft, shear)], axis=-1)
    rate = np.broadcast_to(np.asarray(rate, dtype=dtype), modes)
    residual = np.broadcast_to(np.asarray(residual, dtype=dtype), modes)
    for value in (base, rate, residual):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('material parameters must be finite and nonnegative')
    if np.any(residual > 1):
        raise ValueError('residual fraction must not exceed one')
    if history is None:
        history = CyclicHistory(*(np.zeros(modes, dtype=dtype) for _ in range(4)))
    if any(field.shape != modes or field.dtype != dtype or not np.isfinite(field).all() for field in history):
        raise ValueError('expected finite matching history (env, face, 3)')
    previous, direction, reversal, damage = (np.where(reset, 0, field) for field in history)
    if not np.isin(direction, (-1, 0, 1)).all() or np.any((damage < 0) | (damage > 1)):
        raise ValueError('invalid direction or damage')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = np.broadcast_to(usable, shape)
    adj = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adj / np.where(usable, det, 1)[:, None]).reshape(-1, 2, 2)
    inverse[~usable] = 0
    corners = np.where(valid[..., None, None], current[:, faces], 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse
    green = surface_green_strain(gradient, valid)
    strain = np.stack((green[..., 0, 0], green[..., 1, 1], 2 * green[..., 0, 1]), axis=-1)

    motion = np.sign(strain - previous)
    turning = valid[..., None] & (motion * direction < 0)
    excursion = np.where(turning, previous - reversal, 0)
    damage = np.minimum(1, damage + rate * excursion**2)
    updated = CyclicHistory(np.where(valid[..., None], strain, previous),
                            np.where(valid[..., None] & (motion != 0), motion, direction),
                            np.where(turning, previous, reversal), damage)
    stiffness = np.where(valid[..., None], base * ((1 - damage) + residual * damage), 0)
    stress = stiffness * strain
    tensor = stress[..., [0, 2, 2, 1]].reshape(*shape, 2, 2)
    area = np.where(usable, np.abs(det) * 0.5, 0)
    ends = -area[:, None, None] * (inverse @ (gradient @ tensor).swapaxes(-1, -2))
    face_force = np.concatenate((-ends.sum(axis=2, keepdims=True), ends), axis=2)
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), face_force)
    return ClothCyclicDamage(strain, updated, stiffness, face_force, node_force, valid)
