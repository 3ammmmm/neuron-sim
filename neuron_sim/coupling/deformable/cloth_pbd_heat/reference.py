"""Explicit thermal exchange between cloth and PBD material points."""

from typing import NamedTuple

import numpy as np


class ThermalNodes(NamedTuple):
    temperature: np.ndarray
    capacity: np.ndarray
    fixed: np.ndarray
    valid: np.ndarray


class ThermalStep(NamedTuple):
    temperature: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray


class ClothPbdHeat(NamedTuple):
    cloth: ThermalStep
    pbd: ThermalStep
    area: np.ndarray
    contact_area: np.ndarray
    power: np.ndarray


def cloth_pbd_heat(timestep, position, cloth: ThermalNodes, pbd: ThermalNodes, bindings, weights,
                   fraction, resistance, valid) -> ClothPbdHeat:
    """Exchange power (positive cloth to PBD) from one temperature snapshot.

    Current cloth positions (E,N,3) determine unsigned area. Each (C,2,3)
    binding uses local cloth and PBD indices and (E,C,2,3) barycentric weights.
    Each row owns fraction (E,C) of its face; resistance (E,C) is in m² K/W.
    Disabled or padded rows have zero area. Detached or collapsed rows need
    no weights or resistance. Node fields are (E,N) with independent N per side;
    fixed_power balances the incident power at prescribed temperatures.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 positions')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[:2] != cloth.temperature.shape:
        raise ValueError('expected cloth positions (E,N,3)')
    if bindings.ndim != 3 or bindings.shape[1:] != (2, 3) or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer bindings (C,2,3)')
    shape = (len(position), len(bindings))
    if weights.shape != (*shape, 2, 3) or any(field.shape != shape for field in (fraction, resistance, valid)):
        raise ValueError('inconsistent connection fields')
    if valid.dtype != np.bool_ or any(field.dtype != dtype for field in (weights, fraction, resistance)):
        raise TypeError('expected matching precision and boolean validity')

    enabled = valid.copy()
    for side, nodes in enumerate((cloth, pbd)):
        temperature, capacity, fixed, present = nodes
        if (temperature.ndim != 2 or len(temperature) != shape[0]
                or any(field.shape != temperature.shape for field in nodes[1:])):
            raise ValueError('inconsistent node fields')
        if (temperature.dtype != dtype or capacity.dtype != dtype
                or fixed.dtype != np.bool_ or present.dtype != np.bool_):
            raise TypeError('expected matching node precision and boolean masks')
        free_capacity = capacity[present & ~fixed]
        if not np.isfinite(free_capacity).all() or np.any(free_capacity <= 0):
            raise ValueError('free nodes require finite positive capacity')
        indices = bindings[:, side]
        if np.any(indices < 0) or np.any(indices >= temperature.shape[1]):
            raise ValueError('node index out of range')
        enabled &= present[:, indices].all(axis=-1)

    share = fraction[enabled]
    if not np.isfinite(share).all() or np.any((share < 0) | (share > 1)):
        raise ValueError('expected contact fractions in [0,1]')
    vertices = position[:, bindings[:, 0]][enabled]
    if not np.isfinite(vertices).all():
        raise ValueError('expected finite cloth geometry')
    normal = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    area = np.zeros(shape, dtype=dtype)
    area[enabled] = np.linalg.norm(normal, axis=-1) * 0.5
    contact_area = np.zeros_like(area)
    contact_area[enabled] = area[enabled] * share
    env, row = np.nonzero(contact_area > 0)
    bary = weights[env, row]
    if (not np.isfinite(bary).all() or np.any((bary < 0) | (bary > 1))
            or np.any(abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(dtype).eps)):
        raise ValueError('invalid barycentric weights')
    thermal = resistance[env, row]
    if not np.isfinite(thermal).all() or np.any(thermal <= 0):
        raise ValueError('expected finite positive resistance')

    def interpolate(nodes, side):
        values = nodes.temperature[env[:, None], bindings[row, side]]
        if not np.isfinite(values).all():
            raise ValueError('expected finite connected temperatures')
        return (values * bary[:, side]).sum(axis=-1)

    power = np.zeros_like(area)
    power[env, row] = contact_area[env, row] / thermal * (interpolate(cloth, 0) - interpolate(pbd, 1))

    def update(nodes, side, incoming):
        nodal = np.zeros_like(nodes.temperature)
        np.add.at(nodal, (env[:, None], bindings[row, side]), incoming[:, None] * bary[:, side])
        temperature = nodes.temperature.copy()
        moving = ~nodes.fixed & (nodal != 0)
        temperature[moving] += dt * nodal[moving] / nodes.capacity[moving]
        return ThermalStep(temperature, nodal, np.where(nodes.fixed, -nodal, 0))

    exchanged = power[env, row]
    return ClothPbdHeat(update(cloth, 0, -exchanged), update(pbd, 1, exchanged), area, contact_area, power)
