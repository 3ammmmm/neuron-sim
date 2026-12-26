"""In-plane Fourier conduction on linear cloth triangles."""

from typing import NamedTuple

import numpy as np


class ClothHeatDiffusion(NamedTuple):
    gradient: np.ndarray
    heat_flux: np.ndarray
    face_power: np.ndarray
    nodal_capacity: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray
    temperature: np.ndarray
    valid: np.ndarray


def cloth_heat_diffusion(
    reference, faces, warp, weft, thickness, heat_capacity, temperature, dt, *, source=0, fixed=False,
) -> ClothHeatDiffusion:
    """Advance temperature (E,V) one explicit Euler step on faces (F,3).

    Static UVs (V,2) or (F,3,2) give warp and weft coordinates. Conductivities,
    thickness and volumetric heat capacity broadcast to (E,F); dt to (E,).
    Gradient and Fourier flux density are (E,F,2), before thickness integration.
    Invalid triangles (angle sine <= eps or zero edge) contribute nothing.

    face_power (E,F,3) is conductive power into each corner. nodal_power
    includes prescribed boundary source (E,V), positive inward, zero for
    insulation. fixed_power cancels nodal_power only on boolean fixed nodes.
    Free zero-capacity nodes retain their temperature without a reaction.
    """
    if temperature.ndim != 2:
        raise ValueError('expected temperature (env, vertex)')
    dtype = temperature.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype:
        raise TypeError('expected matching float32 or float64 coordinates and temperatures')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= temperature.shape[1]):
        raise IndexError('face vertex out of bounds')
    if reference.shape == (temperature.shape[1], 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def nonnegative(value, shape):
        field = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError('expected finite nonnegative material parameters and timestep')
        return field

    shape = (len(temperature), len(faces))
    conductivity = np.stack((nonnegative(warp, shape), nonnegative(weft, shape)), axis=-1)
    thickness = nonnegative(thickness, shape)
    heat_capacity = nonnegative(heat_capacity, shape)
    dt = nonnegative(dt, (len(temperature),))[:, None]

    first, second = (reference[:, 1:] - reference[:, :1]).transpose(1, 0, 2)
    det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    scale = np.hypot.reduce(first, axis=1) * np.hypot.reduce(second, axis=1)
    usable = np.abs(det) > np.finfo(dtype).eps * scale
    volume = thickness * (0.5 * np.where(usable, np.abs(det), 0))
    basis = np.stack((second[:, 1], -second[:, 0], -first[:, 1], first[:, 0]), axis=-1).reshape(-1, 2, 2)
    basis /= np.where(usable, det, 1)[:, None, None]
    basis[~usable] = 0

    corners = temperature[:, faces]
    gradient = np.einsum('efi,fij->efj', corners[..., 1:] - corners[..., :1], basis)
    heat_flux = -conductivity * gradient
    ends = volume[..., None] * np.einsum('efj,fij->efi', heat_flux, basis)
    face_power = np.concatenate((-ends.sum(axis=-1, keepdims=True), ends), axis=-1)
    capacity = np.zeros_like(temperature)
    power = np.broadcast_to(np.asarray(source, dtype=dtype), temperature.shape).copy()
    np.add.at(capacity, (slice(None), faces), (volume * heat_capacity / 3)[..., None])
    np.add.at(power, (slice(None), faces), face_power)
    reaction = np.where(fixed, -power, 0)
    updated = temperature.copy()
    active = ~fixed & (capacity > 0) & (dt > 0)
    updated[active] += (dt * power)[active] / capacity[active]
    return ClothHeatDiffusion(gradient, heat_flux, face_power, capacity, power, reaction, updated,
                              np.broadcast_to(usable, shape))
