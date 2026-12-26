"""Conservative calorimetry on prescribed source-to-target particle edges."""

from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.domain.mpm_thermal_remesh.static import BINDING as BINDING
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve import reference as mpm_heat_capacity_curve


class Result(NamedTuple):
    remaining_mass: np.ndarray
    remaining_enthalpy: np.ndarray
    received_mass: np.ndarray
    target_enthalpy: np.ndarray
    target_temperature: np.ndarray
    transfer_mass: np.ndarray
    transfer_enthalpy: np.ndarray
    moved_mass: np.ndarray
    moved_enthalpy: np.ndarray


def _slots(labels):
    slots = {label: slot for slot, label in enumerate(labels) if label >= 0}
    if len(slots) != np.count_nonzero(labels >= 0) or np.any(labels < -1):
        raise ValueError('expected unique nonnegative particle IDs or -1 padding')
    return slots


def run(source_id, source_material, source_mass, source_temperature,
        target_id, target_material, target_mass, from_id, to_id, fraction,
        knot_temperature, specific_heat, reference_temperature, reference_enthalpy):
    """Map (env, edge) source mass fractions between two (env, particle) snapshots.

    IDs are local to each snapshot and environment. Zero edges are padding;
    identity transfers must be explicit. Target masses are checked, not added.
    Empty targets have zero temperature. All ledger enthalpies are extensive.
    """
    dtype = source_mass.dtype
    if any(field.dtype != dtype for field in (target_mass, fraction, reference_enthalpy)):
        raise TypeError('expected common real precision')
    if any(field.dtype.kind != 'i' for field in (source_id, source_material, target_id, target_material,
                                                 from_id, to_id)):
        raise TypeError('expected signed integer IDs and materials')
    for base, fields in ((source_mass, (source_id, source_material, source_temperature)),
                         (target_mass, (target_id, target_material)), (fraction, (from_id, to_id))):
        if base.ndim != 2 or len(base) != len(source_mass) or any(field.shape != base.shape for field in fields):
            raise ValueError('expected matching batched fields')
    if reference_enthalpy.shape != reference_temperature.shape or not np.isfinite(reference_enthalpy).all():
        raise ValueError('expected finite reference enthalpy per material')
    if not np.isfinite(fraction).all() or np.any((fraction < 0) | (fraction > 1)):
        raise ValueError('invalid transfer fraction')
    for mass, labels in ((source_mass, source_id), (target_mass, target_id)):
        if not np.isfinite(mass).all() or np.any(mass < 0) or np.any(mass[labels == -1] != 0):
            raise ValueError('expected finite nonnegative mass and zero padding')

    curve = (knot_temperature, specific_heat, reference_temperature, np.zeros_like(reference_enthalpy))
    active = source_mass > 0
    relative = mpm_heat_capacity_curve.run(source_mass, source_temperature, np.zeros_like(source_mass),
                                           source_material, active, *curve).specific_enthalpy
    specific = relative.copy()
    specific[active] += reference_enthalpy[source_material[active]]
    used = np.zeros_like(source_mass)
    received = np.zeros_like(target_mass)
    enthalpy = np.zeros_like(target_mass)
    heat = np.zeros_like(target_mass)
    transfer_mass = np.zeros_like(fraction)
    transfer_enthalpy = np.zeros_like(fraction)
    donors = np.zeros(target_mass.shape, np.intp)
    donor_temperature = np.zeros_like(target_mass)
    eps = np.finfo(dtype).eps
    for env in range(len(source_mass)):
        sources = _slots(source_id[env])
        targets = _slots(target_id[env])
        seen = set()
        for edge in np.flatnonzero(fraction[env]):
            pair = from_id[env, edge], to_id[env, edge]
            if pair in seen or pair[0] not in sources or pair[1] not in targets:
                raise ValueError('duplicate or unknown transfer edge')
            seen.add(pair)
            src = env, sources[pair[0]]
            dst = env, targets[pair[1]]
            if source_material[src] != target_material[dst]:
                raise ValueError('incompatible materials')
            share = fraction[env, edge]
            used[src] += share
            weight = source_mass[src] * share
            energy = weight * specific[src]
            transfer_mass[env, edge] = weight
            transfer_enthalpy[env, edge] = energy
            received[dst] += weight
            enthalpy[dst] += energy
            heat[dst] += weight * relative[src]
            if weight > 0:
                donors[dst] += 1
                donor_temperature[dst] = source_temperature[src]
    if np.any(used > 1 + eps):
        raise ValueError('source mass consumed more than once')
    if np.any(abs(received - target_mass) > np.maximum(donors, 1) * eps * target_mass):
        raise ValueError('target mass disagrees with transfers')
    remaining = source_mass * np.maximum(1 - used, 0)
    occupied = received > 0
    start = np.zeros_like(received)
    start[occupied] = reference_temperature[target_material[occupied]]
    temperature = mpm_heat_capacity_curve.run(received, start, heat, target_material, occupied,
                                              *curve).particle_temperature
    temperature[donors == 1] = donor_temperature[donors == 1]
    return Result(remaining, remaining * specific, received, enthalpy, temperature,
                  transfer_mass, transfer_enthalpy, transfer_mass.sum(axis=1), transfer_enthalpy.sum(axis=1))
