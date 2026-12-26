"""Particle calorimetry with tabulated specific heat."""

from typing import NamedTuple

import numpy as np


class HeatCapacityCurve(NamedTuple):
    knot_enthalpy: np.ndarray
    initial_specific_enthalpy: np.ndarray
    specific_enthalpy: np.ndarray
    segment: np.ndarray
    particle_temperature: np.ndarray
    initial_energy: np.ndarray
    particle_heat: np.ndarray
    particle_energy: np.ndarray
    external_heat: np.ndarray


def run(mass, temperature, heat, material, valid, knot_temperature, specific_heat,
        reference_temperature, reference_enthalpy) -> HeatCapacityCurve:
    """Apply total particle heat to (env, particle) temperatures without changing inputs.

    Curves are (material, knot); both references are per material, enthalpy per mass.
    Segments are left inclusive: -1 below the table, last knot index at and above
    the last knot. Invalid or nonpositive-mass particles keep T, with segment -2
    and zero ledger. Energies are per particle, external_heat sums accepted heat by env.
    """
    dtype = mass.dtype
    knots = knot_temperature
    fields = (temperature, heat, knots, specific_heat, reference_temperature, reference_enthalpy)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('expected common float32 or float64 precision')
    if material.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer material and boolean valid')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (temperature, heat, material, valid)):
        raise ValueError('expected matching (env, particle) fields')
    if knots.ndim != 2 or knots.shape[1] < 2 or specific_heat.shape != knots.shape:
        raise ValueError('expected matching (material, knot) curves with at least two knots')
    if reference_temperature.shape != (len(knots),) or reference_enthalpy.shape != (len(knots),):
        raise ValueError('expected one reference per material')
    if any(not np.isfinite(field).all() for field in fields[2:]):
        raise ValueError('expected finite material data')
    width = np.diff(knots, axis=1)
    if np.any(width <= 0) or np.any(specific_heat <= 0):
        raise ValueError('expected strictly increasing knots and positive specific heat')
    active = valid & (mass > 0)
    if not np.isfinite(mass[valid]).all() or any(not np.isfinite(field[active]).all() for field in (temperature, heat)):
        raise ValueError('expected finite particle state')
    ids = material[active]
    if np.any(ids < 0) or np.any(ids >= len(knots)):
        raise ValueError('material index out of range')

    slope = np.diff(specific_heat, axis=1) / width
    area = width * (specific_heat[:, :-1] + specific_heat[:, 1:]) * .5
    cumulative = np.zeros_like(knots)
    cumulative[:, 1:] = np.cumsum(area, axis=1)
    slopes = np.pad(slope, ((0, 0), (1, 1)))

    def locate(rows, boundaries, values):
        segment = (boundaries <= values[:, None]).sum(axis=1, dtype=np.int32) - 1
        anchor = (rows, np.maximum(segment, 0))
        return segment, anchor, slopes[rows, segment + 1]

    def local_state(rows, values):
        segment, anchor, gradient = locate(rows, knots[rows], values)
        delta = values - knots[anchor]
        change = gradient * delta
        return segment, anchor, delta * (specific_heat[anchor] + .5 * change), specific_heat[anchor] + change

    _, ref_anchor, ref_area, _ = local_state(np.arange(len(knots)), reference_temperature)
    knot_enthalpy = (reference_enthalpy - ref_area)[:, None] + (cumulative - cumulative[ref_anchor][:, None])
    source, origin, partial, local_capacity = local_state(ids, temperature[active])
    start = knot_enthalpy[origin] + partial
    increment = heat[active] / mass[active]
    target = start + increment
    relative = cumulative[ids] - cumulative[origin][:, None]
    index, anchor, gradient = locate(ids, relative, partial + increment)
    same = index == source
    offset = partial + increment - (cumulative[anchor] - cumulative[origin])
    excess = np.where(same, increment, offset)
    capacity = np.where(same, local_capacity, specific_heat[anchor])
    base = np.where(same, temperature[active], knots[anchor])
    final_capacity = np.sqrt(np.maximum(capacity**2 + 2 * gradient * excess, 0))
    final = base + 2 * excess / (capacity + final_capacity)
    final = np.where(offset == 0, knots[anchor], final)

    initial = np.zeros_like(mass)
    updated = np.zeros_like(mass)
    initial[active] = start
    updated[active] = target
    segment = np.full(mass.shape, -2, np.int32)
    segment[active] = index
    result = temperature.copy()
    result[active] = np.where(heat[active] == 0, temperature[active], final)
    received = np.where(active, heat, 0)
    weight = np.where(active, mass, 0)
    return HeatCapacityCurve(knot_enthalpy, initial, updated, segment, result, weight * initial,
                             received, weight * updated, received.sum(axis=1))
