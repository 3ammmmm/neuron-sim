"""Convert membrane damping work to nodal heat."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_membrane_damping.reference import cloth_membrane_damping


class ClothDissipationHeat(NamedTuple):
    strain_rate: np.ndarray
    power: np.ndarray
    face_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray
    face_temperature: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    valid: np.ndarray


def cloth_dissipation_heat(
    reference, position, velocity, faces, temperature, heat_capacity, dt, *,
    warp, weft, shear, reference_temperature, alpha_warp, alpha_weft, active=True,
) -> ClothDissipationHeat:
    """Advance (E,V) temperatures from (E,V,3) positions and velocities.

    Static UVs are (V,2) or (T,3,2) for triangles (T,3). Face parameters
    broadcast to (E,T), lumped heat capacity to (E,V), dt to (E,).
    The last axis of strain_rate and area-integrated power is warp, weft,
    engineering shear (Duu, Dvv, 2Duv for Green strain rate D). All work
    becomes heat, split equally among corners before temperature changes.
    The updated mean temperature sets the metric in original edge coordinates.
    Inactive or degenerate reference faces have zero fields and false validity.
    """
    damping = cloth_membrane_damping(reference, position, velocity, faces, 0, 0, active)
    valid = damping.valid
    dtype = position.dtype
    if temperature.shape != position.shape[:2] or temperature.dtype != dtype:
        raise ValueError('expected temperatures (env, vertex) matching position precision')
    capacity = np.broadcast_to(np.asarray(heat_capacity, dtype=dtype), temperature.shape)
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(position),))
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError('expected finite positive nodal heat capacity')
    if not np.all(np.isfinite(step) & (step >= 0)):
        raise ValueError('expected finite nonnegative time step')

    def material(value):
        return np.where(valid, np.broadcast_to(np.asarray(value, dtype=dtype), valid.shape), 0)

    viscosity = np.stack([material(value) for value in (warp, weft, shear)], axis=-1)
    if not np.all(np.isfinite(viscosity) & (viscosity >= 0)):
        raise ValueError('expected finite nonnegative viscosities')
    tensor = damping.strain_rate
    rate = np.stack((tensor[..., 0, 0], tensor[..., 1, 1], 2 * tensor[..., 0, 1]), axis=-1)
    corners = reference[faces] if reference.ndim == 2 else reference
    edges = corners[:, 1:] - corners[:, :1]
    first, second = edges.transpose(1, 0, 2)
    area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    power = np.where(valid, area, 0)[..., None] * viscosity * rate**2
    face_heat = step[:, None] * power.sum(axis=-1)
    node_heat = np.zeros_like(temperature)
    np.add.at(node_heat, (slice(None), faces), face_heat[..., None] / 3)
    updated = temperature + node_heat / capacity

    mean = np.where(valid, updated[:, faces].mean(axis=-1), 0)
    alpha = np.stack((material(alpha_warp), material(alpha_weft)), axis=-1)
    stretch = np.where(valid[..., None], 1 + alpha * (mean - material(reference_temperature))[..., None], 0)
    if np.any(valid[..., None] & (~np.isfinite(stretch) | (stretch <= 0))):
        raise ValueError('expected finite positive thermal stretches')
    target = edges * stretch[..., None, :]
    metric = target @ target.swapaxes(-1, -2)
    return ClothDissipationHeat(rate, power, face_heat, node_heat, updated, mean, stretch, metric, valid)
