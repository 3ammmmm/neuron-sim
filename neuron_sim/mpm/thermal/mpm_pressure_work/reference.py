"""Explicit pressure work and thermal pressure feedback for MPM particles."""

from typing import NamedTuple

import numpy as np


class PressureWork(NamedTuple):
    volume_change: np.ndarray
    pressure_before: np.ndarray
    work: np.ndarray
    specific_energy: np.ndarray
    temperature: np.ndarray
    pressure: np.ndarray
    grid_force: np.ndarray
    energy_before: np.ndarray
    energy_after: np.ndarray
    total_work: np.ndarray
    residual: np.ndarray
    valid: np.ndarray
    abnormal: np.ndarray


def mpm_pressure_work(mass, volume_before, volume_after, specific_energy, specific_heat,
                      reference_volume, bulk_modulus, thermal_pressure_coefficient,
                      node_index, weight_gradient, particle_valid, neighbor_valid, nnode,
                      *, reference_pressure=0, reference_temperature=0) -> PressureWork:
    """Advance e (J/kg) with left-endpoint work -p_old (V_new - V_old).

    T = e / cv and p = p_ref + K (1 - V / V_ref) + beta (T - T_ref)
    at both endpoints. Positive pressure is compressive; no viscosity or
    conduction. Spatial grid forces use +V_new p_new grad N (stress -p I).

    Scalars broadcast to mass (env, particle) in its precision. Local node
    indices and masks append a slot axis, spatial gradients append xyz too.
    Grid force is (env, nnode, 3). The four energy totals are per environment
    in joules, counting only valid particles, even those without neighbors.
    Disabled or massless slots are empty. Failed occupied slots are abnormal.
    Both retain e and emit zero derived quantities. Signed volume change is
    negative for compression, positive for expansion, zero for isochoric flow.
    """
    dtype = mass.dtype

    def field(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), mass.shape)

    old, new, initial = map(field, (volume_before, volume_after, reference_volume))
    energy, capacity = map(field, (specific_energy, specific_heat))
    bulk, beta = map(field, (bulk_modulus, thermal_pressure_coefficient))
    base, origin = map(field, (reference_pressure, reference_temperature))

    def pressure(volume, temperature):
        return base + bulk * (1 - volume / initial) + beta * (temperature - origin)

    occupied = particle_valid & (mass != 0)
    valid = occupied & np.isfinite(bulk) & (bulk >= 0)
    for value in (mass, old, new, initial, capacity):
        valid &= np.isfinite(value) & (value > 0)
    with np.errstate(all='ignore'):
        change = new - old
        before = pressure(old, energy / capacity)
        work = -before * change
        updated = energy + work / mass
        temperature = updated / capacity
        after = pressure(new, temperature)
        load = new * after
        start, end = mass * energy, mass * updated
    for value in (before, work, updated, temperature, after, load, start, end):
        valid &= np.isfinite(value)
    updated[~valid] = energy[~valid]
    for value in (change, before, work, temperature, after, load, start, end):
        value[~valid] = 0

    active = valid[..., None] & neighbor_valid & np.any(weight_gradient != 0, axis=-1)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node index outside grid')
    force = np.zeros((len(mass), nnode, 3), dtype=dtype)
    np.add.at(force, (env, node), load[env, particle, None] * weight_gradient[env, particle, slot])
    first, last, total = start.sum(1), end.sum(1), work.sum(1)
    return PressureWork(change, before, work, updated, temperature, after, force,
                        first, last, total, last - first - total, valid, occupied & ~valid)
