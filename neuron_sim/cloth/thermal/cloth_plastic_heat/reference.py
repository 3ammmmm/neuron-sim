"""Perfect plasticity and local heat deposition on material triangles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.surface_green_strain import surface_green_strain


class ClothPlasticHeat(NamedTuple):
    valid: np.ndarray
    strain: np.ndarray
    plastic_strain: np.ndarray
    elastic_strain: np.ndarray
    elastic_energy: np.ndarray
    plastic_work: np.ndarray
    face_heat: np.ndarray
    node_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


def cloth_plastic_heat(
    reference: np.ndarray, position: np.ndarray, faces: np.ndarray, temperature: np.ndarray,
    heat_capacity, stiffness, yield_strain, heat_fraction, plastic_strain=0, active=True, fixed=False,
) -> ClothPlasticHeat:
    """Advance one strain increment from (E,V,3) positions and (E,V) temperatures.

    Static UVs are (V,2) or (F,3,2) in faces (F,3) order. Stiffness,
    strain limits and additive permanent history broadcast to (E,F,3)
    ordered as Green warp, weft and engineering shear (Euu,Evv,2Euv).
    Axial flow is tensile only; shear flows in either direction. Pass
    plastic_strain and temperature back on the next call. Inactive or
    degenerate UV faces freeze history and give zero response.

    Face totals (E,F) are stored elastic energy and incremental plastic
    work (yield stress times absolute plastic increment), in joules per
    triangle, integrated over original UV area. Only the fraction [0,1]
    of plastic work heats the nodes. Fraction and active broadcast to
    (E,F); capacity (J/K) and fixed to (E,V). Fixed or zero-capacity
    nodes transfer their node_heat to boundary_heat without warming.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected positions (env, vertex, 3) and temperatures (env, vertex)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or temperature.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (position.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array)):
            raise ValueError('expected finite material and thermal fields')
        return array

    shape = (len(position), len(faces))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean active and fixed masks')
    stiffness = field(stiffness, (*shape, 3))
    limit = field(yield_strain, (*shape, 3))
    history = field(plastic_strain, (*shape, 3))
    fraction = field(heat_fraction, shape)
    capacity = field(heat_capacity, temperature.shape)
    if np.any(stiffness < 0) or np.any(limit < 0) or np.any(history[..., :2] < 0):
        raise ValueError('expected nonnegative stiffness, yield limits and axial history')
    if np.any((fraction < 0) | (fraction > 1)) or np.any(capacity < 0) or not np.all(np.isfinite(temperature)):
        raise ValueError('expected heat fraction in [0,1], nonnegative capacity and finite temperature')

    first, second = np.moveaxis(reference[:, 1:] - reference[:, :1], 1, 0)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=-1) * np.hypot.reduce(second, axis=-1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    valid = active & usable
    area = np.where(valid, 0.5 * np.abs(det), 0)
    adj = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1)
    inverse = (adj / np.where(usable, det, 1)[:, None]).reshape(-1, 2, 2)
    corners = np.where(valid[..., None, None], position[:, faces], 0)
    gradient = (corners[:, :, 1:] - corners[:, :, :1]).swapaxes(-1, -2) @ inverse
    green = surface_green_strain(gradient, valid)
    strain = np.stack((green[..., 0, 0], green[..., 1, 1], 2 * green[..., 0, 1]), axis=-1)

    updated = np.maximum(history, strain - limit)
    updated[..., 2] = np.minimum(updated[..., 2], strain[..., 2] + limit[..., 2])
    updated = np.where(valid[..., None], updated, history)
    elastic = np.where(valid[..., None], strain - updated, 0)
    energy = 0.5 * area * np.sum(stiffness * elastic**2, axis=-1)
    work = area * np.sum(stiffness * limit * np.abs(updated - history), axis=-1)
    face_heat = fraction * work
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), faces), face_heat[..., None] / 3)
    held = fixed | (capacity == 0)
    boundary = np.where(held, node_heat, 0)
    warmed = temperature.copy()
    warming = ~held & (node_heat > 0)
    warmed[warming] += node_heat[warming] / capacity[warming]
    return ClothPlasticHeat(valid, strain, updated, elastic, energy, work, face_heat, node_heat, boundary, warmed)
