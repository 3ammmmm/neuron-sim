"""SPH species diffusion followed by explicit conduction on the same slots."""

import numpy as np

from neuron_sim.sph.transport.sph_species_heat.static import BINDING as BINDING
from neuron_sim.sph.transport.sph_heat_transport.reference import sph_heat_transport
from neuron_sim.sph.transport.sph_scalar_transport.reference import run as transport


def sph_species_heat(pos, mass, density, concentration, specific_heat, temperature, conductivity,
                     smoothing_length, diffusivity, dt, valid, pair, pair_valid, fixed, commit=True):
    """Advance independent fractions (E,N,S) in pos (E,N,3) precision.

    Each channel stores mass * concentration, with positive specific_heat
    (S,) in J/(kg K). Carrier mass and density are unchanged. Empty particles
    can receive material; without final capacity they keep T and do not conduct.
    Inputs fixed, valid are (E,N); fixed pins only temperature, not species.
    Pair and particle ledgers are inward kg or J per step. fixed_heat > 0
    means reservoir uptake, so sum(delta enthalpy + fixed_heat) = 0.

    Disabled or nonphysical particles retain state with zero derived fields.
    Mixing uses incoming capacity times (donor T - local T): outgoing material
    leaves at local T, so it changes capacity but not the retained temperature.
    commit (scalar or E) gates both phases atomically. Nonfinite trial results
    also roll back the whole environment and clear its transfer ledgers.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (env, particle, 3)')
    fraction = np.asarray(concentration, dtype=dtype)
    if fraction.ndim != 3 or fraction.shape[:2] != pos.shape[:2] or not fraction.shape[2]:
        raise ValueError('expected concentration (env, particle, species)')
    cp = np.asarray(specific_heat, dtype=dtype)
    if cp.shape != fraction.shape[2:] or not np.all(np.isfinite(cp) & (cp > 0)):
        raise ValueError('expected positive finite specific_heat (species,)')
    fields = [np.asarray(value, dtype=dtype) for value in (mass, density, temperature, conductivity)]
    mass, density, initial, conductivity = fields
    valid, fixed = np.asarray(valid, bool), np.asarray(fixed, bool)
    if any(field.shape != pos.shape[:2] for field in (*fields, valid, fixed)):
        raise ValueError('particle fields must match pos')
    requested = np.broadcast_to(np.asarray(commit, bool), (len(pos),))
    step = np.broadcast_to(np.asarray(dt, dtype=dtype), (len(pos),))
    active = valid & np.isfinite(pos).all(axis=-1)
    for field in fields:
        active &= np.isfinite(field)
    active &= (mass > 0) & (density > 0) & (conductivity >= 0)
    active &= ((fraction >= 0) & (fraction <= 1)).all(axis=-1)
    enabled = active & requested[:, None]
    pair = np.asarray(pair)
    pair_valid = np.asarray(pair_valid, bool)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        moved = transport(pos, mass, density, fraction, smoothing_length, diffusivity, step,
                          enabled, pair, pair_valid)
        transfers = moved['pair_exchange']
        inventory = np.zeros_like(fraction)
        inventory[active] = moved['concentration'][active] * mass[active, None]
        capacity = (inventory * cp).sum(axis=-1)

        env, slot = np.nonzero(pair_valid)
        index = (env[:, None], pair[env, slot])
        received = (np.maximum(transfers[env, slot], 0) * cp).sum(axis=-1)
        old = np.where(enabled & (fixed | (fraction > 0).any(axis=-1)), initial, 0)
        incoming = received * old[index][:, ::-1]
        pair_carried = np.zeros(pair.shape, dtype)
        pair_carried[env, slot] = incoming - incoming[:, ::-1]
        carried = np.zeros_like(initial)
        np.add.at(carried, index, pair_carried[env, slot])

        excess = np.zeros_like(initial)
        np.add.at(excess, index, received * (old[index][:, ::-1] - old[index]))
        mixed = initial.copy()
        changing = enabled & (capacity > 0) & ~fixed & ((excess != 0) | (old != initial))
        mixed[changing] = old[changing] + excess[changing] / capacity[changing]
        conduction = sph_heat_transport(pos, mass, density, mixed, conductivity, capacity,
                                        smoothing_length, step, enabled, pair, pair_valid, fixed,
                                        np.zeros_like(initial))
        pair_heat = step[:, None, None] * conduction['pair_heat_rate']
        heat = step[:, None] * conduction['heat_rate']
        fixed_heat = np.where(fixed, excess, 0) + conduction['fixed_heat']
        final = conduction['temperature']
        enthalpy = capacity * np.where(enabled, final, 0)
        committed = requested.copy()
        ledgers = (transfers, moved['exchange'], pair_carried, carried, pair_heat, heat, fixed_heat)
        for value in (*ledgers, inventory, capacity, enthalpy):
            committed &= np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
        for value in ledgers:
            value[~committed] = 0
        restore = active & ~committed[:, None]
        inventory[restore] = fraction[restore] * mass[restore, None]
        capacity[~committed] = (inventory[~committed] * cp).sum(axis=-1)
        enthalpy[~committed] = capacity[~committed] * np.where(active, initial, 0)[~committed]
        final[~committed] = initial[~committed]
        moved['concentration'][~committed] = fraction[~committed]
    return dict(concentration=moved['concentration'], inventory=inventory, heat_capacity=capacity,
                temperature=final, enthalpy=enthalpy, pair_exchange=transfers, exchange=moved['exchange'],
                pair_carried_heat=pair_carried, carried_heat=carried, pair_heat=pair_heat, heat=heat,
                fixed_heat=fixed_heat, thermal_valid=active & (capacity > 0), committed=committed)
