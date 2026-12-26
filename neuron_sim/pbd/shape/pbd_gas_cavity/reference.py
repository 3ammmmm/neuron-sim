"""Fixed-mass ideal gas coupled to a compliant triangular boundary."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.shape.pbd_connected_chambers.reference import _topology


class GasCavityStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    volume: np.ndarray
    pressure: np.ndarray
    node_force: np.ndarray
    next_volume: np.ndarray
    boundary_work: np.ndarray
    next_internal_energy: np.ndarray
    next_temperature: np.ndarray
    next_pressure: np.ndarray
    cavity_valid: np.ndarray


def _measure(position, triangles, face_cavity, anchors, enabled):
    start, middle, end = (position[:, column] for column in triangles.T)
    normal = np.cross(middle - start, end - start)
    offset = start - position[:, anchors[face_cavity]]
    volume = np.zeros(enabled.shape, position.dtype)
    np.add.at(volume, (slice(None), face_cavity), np.sum(offset * normal, axis=-1))
    return np.where(enabled, volume / 6, 0), normal


def pbd_gas_cavity(timestep, position, velocity, acceleration, inv_mass, triangles, face_cavity,
                   internal_energy, gas_mass, specific_heat, gamma, external_pressure, cavity_valid,
                   rest_length, compliance, endpoints, valid, constraint_valid, iterations) -> GasCavityStep:
    """Advance one explicit pressure step with XPBD distance constraints.

    Outward triangles (F,3) have cavity labels (F,); list both sides of
    shared walls with opposite winding. Gas fields (E,C) hold total U,
    constant mass, specific heat at constant volume, heat capacity ratio,
    ambient pressure and enable mask. Particle vectors (E,P,3) include
    already mass-scaled acceleration. Edge inputs follow pbd_compliant_step.

    Start pressure (gamma-1)*U/V drives the boundary relative to ambient;
    node_force includes fixed supports. Work by the gas uses absolute start
    pressure and committed volume change. Feed next_internal_energy back
    with position and velocity. Disabled or padded shells give zero volume.
    Nonpositive volumes retain their sign; invalid starts give no load.
    If either volume is invalid, retain U, zero work and next diagnostics,
    and clear cavity_valid without rolling back shared particle motion.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or valid.shape != position.shape[:2] or valid.dtype != bool:
        raise ValueError('expected positions (E,P,3) and boolean validity (E,P)')
    if any(field.shape != position.shape for field in (velocity, acceleration)) or inv_mass.shape != valid.shape:
        raise ValueError('expected matching particle arrays')
    fields = internal_energy, gas_mass, specific_heat, gamma, external_pressure
    if (cavity_valid.ndim != 2 or len(cavity_valid) != len(position) or cavity_valid.dtype != bool
            or any(field.shape != cavity_valid.shape for field in fields)):
        raise ValueError('expected matching gas fields and boolean mask (E,C)')
    if position.dtype not in (np.float32, np.float64) or any(
            field.dtype != position.dtype for field in (*fields, velocity, acceleration, inv_mass)):
        raise TypeError('expected matching float32 or float64 arrays')

    count = cavity_valid.shape[1]
    _topology(triangles, face_cavity, np.arange(count), position.shape[1], count, count)
    anchors = triangles[np.unique(face_cavity, return_index=True)[1], 0]
    enabled = cavity_valid.copy()
    np.logical_and.at(enabled, (slice(None), face_cavity), valid[:, triangles].all(axis=-1))
    volume, normal = _measure(np.where(valid[..., None], position, 0), triangles, face_cavity, anchors, enabled)
    active = enabled & np.isfinite(volume) & (volume > 0)
    if (any(not np.isfinite(field[active]).all() for field in fields)
            or np.any(internal_energy[active] < 0) or np.any(external_pressure[active] < 0)
            or np.any(gas_mass[active] <= 0) or np.any(specific_heat[active] <= 0) or np.any(gamma[active] <= 1)):
        raise ValueError('expected nonnegative energy and ambient pressure, positive mass and cv, gamma > 1')
    pressure = np.zeros_like(volume)
    pressure[active] = (gamma[active] - 1) * internal_energy[active] / volume[active]
    difference = np.zeros_like(volume)
    difference[active] = pressure[active] - external_pressure[active]
    corner = np.zeros_like(normal)
    np.multiply(normal / 6, difference[:, face_cavity, None], out=corner, where=active[:, face_cavity, None])
    force = np.zeros_like(position)
    np.add.at(force, (slice(None), triangles), corner[:, :, None, :])
    step = pbd_compliant_step(timestep, position, velocity, acceleration + inv_mass[..., None] * force,
                              inv_mass, rest_length, compliance, endpoints, valid, constraint_valid, iterations, 1)

    final, _ = _measure(step.position, triangles, face_cavity, anchors, enabled)
    settled = active & np.isfinite(final) & (final > 0)
    work = np.zeros_like(volume)
    work[settled] = pressure[settled] * (final[settled] - volume[settled])
    energy = internal_energy.copy()
    energy[settled] -= work[settled]
    if np.any(energy[settled] < 0):
        raise ValueError('boundary work exceeds internal energy; reduce timestep')
    temperature = np.zeros_like(volume)
    temperature[settled] = energy[settled] / (gas_mass[settled] * specific_heat[settled])
    next_pressure = np.zeros_like(volume)
    next_pressure[settled] = (gamma[settled] - 1) * energy[settled] / final[settled]
    return GasCavityStep(*step, volume, pressure, force, final, work, energy, temperature, next_pressure, settled)
