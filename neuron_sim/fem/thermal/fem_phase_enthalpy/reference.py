"""Lumped enthalpy balance for linear reference tetrahedra."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_heat_transfer.reference import fem_heat_transfer
from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemPhaseEnthalpy(NamedTuple):
    invalid_tets: np.ndarray
    faces: np.ndarray
    initial_enthalpy: np.ndarray
    initial_temperature: np.ndarray
    initial_fraction: np.ndarray
    element_power: np.ndarray
    face_power: np.ndarray
    nodal_heat: np.ndarray
    fixed_heat: np.ndarray
    net_heat: np.ndarray
    enthalpy: np.ndarray
    temperature: np.ndarray
    liquid_fraction: np.ndarray
    element_fraction: np.ndarray
    conductivity: np.ndarray
    heat_capacity: np.ndarray


def fem_phase_enthalpy(
    reference, tets, solid_capacity, liquid_capacity, latent_heat, solidus, liquidus,
    solid_conductivity, liquid_conductivity, dt, *, enthalpy=None, temperature=None,
    plateau_fraction=0, external_heat=0, heat_flux=0, convection=0, ambient=0, fixed=False,
) -> FemPhaseEnthalpy:
    """Supply either total enthalpy or temperature (env, node), then carry enthalpy forward.

    Volumetric capacities, latent heat and conductivities broadcast to (env, tet).
    Phase temperatures broadcast to (env, node): incident materials share a local
    transition interval. H = Cs*T below solidus; between phase lines the sensible
    slope is (Cs+Cl)/2 and latent heat accrues linearly. Above liquidus the slope
    is Cl. For coincident lines plateau_fraction resolves T exactly at melting
    (solid by default, always solid there if latent heat is also zero).

    Surface inputs follow fem_heat_transfer. external_heat is already integrated
    over the step (positive inward). nodal_heat precedes fixed_heat reactions;
    net_heat sums external, surface and thermostat heat per environment. Fixed
    nodes keep their state. Isolated nodes ignore loads and have no phase.
    Returned element properties are centroid mixtures for the next step.
    """
    if (enthalpy is None) == (temperature is None):
        raise ValueError('supply exactly one of enthalpy and temperature')
    state = temperature if enthalpy is None else enthalpy
    if state.ndim != 2 or state.shape[1] != len(reference) or reference.shape != (len(reference), 3):
        raise ValueError('expected state (env, node) and reference (node, 3)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or state.dtype != dtype:
        raise TypeError('expected common float32 or float64 precision')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedra (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')
    fixed = np.broadcast_to(fixed, state.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def field(value, shape=state.shape):
        result = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(result).all():
            raise ValueError('expected finite thermal inputs')
        return result

    tet_shape = (len(state), len(tets))
    solid, liquid, latent, cold, hot = (field(value, tet_shape) for value in (
        solid_capacity, liquid_capacity, latent_heat, solid_conductivity, liquid_conductivity,
    ))
    start, end = field(solidus), field(liquidus)
    step = field(dt, (len(state),))[:, None]
    if (not np.isfinite(state).all() or np.any(start > end) or np.any(step < 0)
            or np.any(solid <= 0) or np.any(liquid <= 0) or np.any(latent < 0)
            or np.any(cold < 0) or np.any(hot < 0)):
        raise ValueError('invalid state, phase interval, material or step')

    nodes = np.sort(tets, axis=1)
    first, second, third = np.moveaxis(_edges(reference, nodes), -1, 0)
    share = abs(np.sum(first * np.cross(second, third), axis=-1)) / 24
    share[np.any(nodes[:, 1:] == nodes[:, :-1], axis=1)] = 0

    def lump(value):
        total = np.zeros_like(state)
        np.add.at(total, (np.arange(len(state))[:, None, None], nodes), (share * value)[..., None])
        return total

    lower_capacity, upper_capacity = lump(solid), lump(liquid)
    active = lower_capacity > 0
    width = end - start
    lower = lower_capacity * start
    span = (lower_capacity + upper_capacity) * (width / 2) + lump(latent)
    upper = lower + span

    def recover(energy):
        excess = energy - lower
        fraction = np.divide(excess, span, out=(excess > 0).astype(dtype), where=span > 0)
        fraction = np.where((span > 0) & (energy >= upper), 1, fraction)
        fraction = np.where(active, np.clip(fraction, 0, 1), 0)
        temp = np.where(fraction == 1, end, start + width * fraction)
        np.divide(energy, lower_capacity, out=temp, where=active & (energy < lower))
        temp += np.divide(energy - upper, upper_capacity, out=np.zeros_like(state), where=active & (energy > upper))
        return np.where(active, temp, 0), fraction

    if enthalpy is None:
        plateau = field(plateau_fraction)
        if np.any((plateau < 0) | (plateau > 1)):
            raise ValueError('plateau fraction outside [0, 1]')
        fraction = np.divide(temperature - start, width, out=np.where(span > 0, plateau, 0), where=width > 0)
        fraction = np.where(temperature < start, 0, np.where(temperature > end, 1, fraction))
        fraction = np.where(active, fraction, 0)
        enthalpy = np.where(temperature < start, lower_capacity * temperature,
                            lower + span * fraction + upper_capacity * np.maximum(temperature - end, 0))
    else:
        temperature, fraction = recover(enthalpy)

    def centroid(values):
        return np.where(share > 0, values[:, tets].mean(axis=-1), 0)

    def mix(left, right, ratio):
        return np.where(share > 0, (1 - ratio) * left + ratio * right, 0)

    conductivity = mix(cold, hot, centroid(fraction))
    flow = fem_heat_transfer(reference, tets, conductivity, solid, temperature, 0,
                             heat_flux=heat_flux, convection=convection, ambient=ambient)
    source = np.where(active, field(external_heat), 0)
    heat = step * flow.nodal_power + source
    reaction = np.where(fixed, -heat, 0)
    net = step[:, 0] * flow.boundary_power + (source + reaction).sum(axis=1)
    updated = np.where(fixed, enthalpy, enthalpy + heat)
    final, phase = recover(updated)
    unchanged = fixed | (heat == 0)
    final = np.where(unchanged, temperature, final)
    phase = np.where(unchanged, fraction, phase)
    ratio = centroid(phase)
    return FemPhaseEnthalpy(
        flow.invalid_tets, flow.faces, enthalpy, temperature, fraction, flow.element_power,
        flow.face_power, heat, reaction, net, updated, final, phase, ratio,
        mix(cold, hot, ratio), mix(solid, liquid, ratio),
    )
