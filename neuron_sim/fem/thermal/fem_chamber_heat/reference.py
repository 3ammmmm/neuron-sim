"""Explicit ideal-gas energy balance on moving closed FEM walls."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_chamber_heat.static import BINDING as BINDING
from neuron_sim.fem.loads.fem_cavity_pressure.reference import _anchors


class FemChamberHeat(NamedTuple):
    volume: np.ndarray
    area: np.ndarray
    valid: np.ndarray
    face_heat: np.ndarray
    nodal_heat: np.ndarray
    support_heat: np.ndarray
    temperature: np.ndarray
    gas_heat: np.ndarray
    boundary_work: np.ndarray
    internal_energy: np.ndarray
    gas_temperature: np.ndarray
    pressure: np.ndarray
    pressure_diff: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray


def _geometry(position, faces, cavity):
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if np.any(faces < 0) or np.any(faces >= position.shape[1]):
        raise IndexError('face node out of bounds')
    if cavity.shape != (len(faces),) or cavity.dtype.kind not in 'iu':
        raise ValueError('expected one integer cavity ID per face')
    anchors = _anchors(faces, cavity)
    volume = np.zeros((len(position), len(anchors)), position.dtype)
    complete = np.ones_like(volume, dtype=bool)
    groups = (slice(None), cavity)
    with np.errstate(invalid='ignore', over='ignore'):
        first, second, third = position[:, faces].transpose(2, 0, 1, 3)
        vector = np.cross(second - first, third - first) / 2
        area = np.linalg.norm(vector, axis=-1)
        usable = np.isfinite(area) & (area > 0)
        np.logical_and.at(complete, groups, usable)
        offset = first - position[:, anchors[cavity]]
        np.add.at(volume, groups, np.sum(offset * vector, axis=-1))
    volume = np.where(complete & np.isfinite(volume), volume / 3, 0)
    return volume, np.where(usable, area, 0), vector


def fem_chamber_heat(position, faces, cavity, temperature, capacity, previous_volume, internal_energy,
                     gas_capacity, gamma, external_pressure, coefficient, dt, fixed=False, insulated=False,
                     active=True) -> FemChamberHeat:
    """Advance from previous_volume and total U to the supplied (env,node,3) geometry.

    Outward faces (face,3) carry contiguous cavity IDs (face,). Gas parameters
    and active broadcast to (env,cavity), coefficient and insulated to (env,face),
    capacity and fixed to temperature (env,node), dt to (env,). Gas capacity is
    total m*cv. Use initial U/(m*cv) for convection and initial absolute pressure
    for work by the gas. Updated gauge pressure loads all nodes, even thermostats.

    Heat is positive into each recipient. Fixed temperatures retain their input
    values and support_heat accounts for their share. Insulation suppresses only
    heat. Inactive or invalid volumes preserve U, with zero gas diagnostics,
    exchange, work and loads. Nonfinite or collapsed faces invalidate the shell.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected position (env,node,3) and temperature (env,node)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or temperature.dtype != dtype:
        raise TypeError('position and temperature must share float32 or float64 dtype')
    volume, area, vector = _geometry(position, faces, cavity)

    def field(value, shape=volume.shape):
        values = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(values).all():
            raise ValueError('expected finite thermal and gas fields')
        return values

    fixed = np.broadcast_to(fixed, temperature.shape)
    insulated = np.broadcast_to(insulated, area.shape)
    active = np.broadcast_to(active, volume.shape)
    if any(mask.dtype != bool for mask in (fixed, insulated, active)):
        raise TypeError('expected boolean masks')
    capacity = field(capacity, temperature.shape)
    coefficient = field(coefficient, area.shape)
    dt = field(dt, (len(position),))
    if not np.isfinite(temperature).all() or np.any(capacity[~fixed] <= 0):
        raise ValueError('expected finite temperature and positive free node capacity')
    if np.any(coefficient < 0) or np.any(dt < 0):
        raise ValueError('expected nonnegative coefficient and dt')
    energy, gas_capacity, gamma, outside = map(field, (internal_energy, gas_capacity, gamma, external_pressure))
    if np.any(energy < 0) or np.any(gas_capacity <= 0) or np.any(gamma <= 1) or np.any(outside < 0):
        raise ValueError('expected nonnegative energy and external pressure, positive gas capacity and gamma > 1')

    previous = np.broadcast_to(np.asarray(previous_volume, dtype=dtype), volume.shape)
    valid = active & (volume > 0) & np.isfinite(previous) & (previous > 0)
    exchange = valid[:, cavity] & ~insulated
    scale = np.where(exchange, coefficient, 0) * area * dt[:, None]
    delta = (energy / gas_capacity)[:, cavity, None] - temperature[:, faces]
    local = (delta + delta.sum(axis=-1, keepdims=True)) * (scale / 12)[..., None]
    face_heat = local.sum(axis=-1)
    nodal_heat = np.zeros_like(temperature)
    np.add.at(nodal_heat, (slice(None), faces), local)
    support_heat = np.where(fixed, nodal_heat, 0)
    updated = temperature.copy()
    changing = ~fixed & (nodal_heat != 0)
    updated[changing] += nodal_heat[changing] / capacity[changing]

    gas_heat = np.zeros_like(volume)
    np.subtract.at(gas_heat, (slice(None), cavity), face_heat)
    work = np.zeros_like(volume)
    initial_pressure = (gamma[valid] - 1) * energy[valid] / previous[valid]
    work[valid] = initial_pressure * (volume[valid] - previous[valid])
    energy = energy + gas_heat - work
    if np.any(energy < 0):
        raise ValueError('negative updated gas energy; reduce heat or volume step')
    gas_temperature = np.where(valid, energy / gas_capacity, 0)
    pressure = np.zeros_like(volume)
    pressure[valid] = (gamma[valid] - 1) * energy[valid] / volume[valid]
    difference = np.where(valid, pressure - outside, 0)
    face_force = difference[:, cavity, None] * np.where(valid[:, cavity, None], vector, 0)
    node_force = np.zeros_like(position)
    np.add.at(node_force, (slice(None), faces), face_force[:, :, None, :] / 3)
    return FemChamberHeat(volume, area, valid, face_heat, nodal_heat, support_heat, updated, gas_heat,
                          work, energy, gas_temperature, pressure, difference, face_force, node_force)
