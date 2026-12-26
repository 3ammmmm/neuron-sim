"""Moving heat sources, conduction and thermostats on a frozen MPM stencil."""

from math import prod
from typing import NamedTuple

import numpy as np

from neuron_sim.mpm.core.mpm_source_boundary_path.static import BINDING as BINDING
from neuron_sim.mpm.core.mpm_source_boundary_path.static import MIDPOINTS
from neuron_sim.mpm.thermal.mpm_heat_capacity_curve.reference import run as calorimetry
from neuron_sim.mpm.thermal.mpm_heat_transfer.reference import _conduct


class SourceBoundaryPath(NamedTuple):
    particle_enthalpy: np.ndarray
    particle_temperature: np.ndarray
    input_heat: np.ndarray
    fixed_heat: np.ndarray
    enthalpy_change: np.ndarray
    supplied_heat: np.ndarray
    unabsorbed_heat: np.ndarray
    source_particle_heat: np.ndarray
    grid_temperature: np.ndarray
    conduction_heat: np.ndarray
    step_fixed_heat: np.ndarray
    step_enthalpy: np.ndarray
    step_temperature: np.ndarray


def _deposit(left, right, crossings, start, velocity, points, sizes, radius, power):
    cuts = np.sort(np.clip(crossings, left[..., None], right[..., None]), axis=-1)
    missed = np.zeros_like(power)
    deposited = np.zeros_like(sizes)
    for stop in (*np.moveaxis(cuts, -1, 0), right):
        width = stop - left
        if np.any(width > 0):
            portion = power * width / len(MIDPOINTS)
            for fraction in MIDPOINTS:
                center = start + velocity * (left + fraction * width)[..., None]
                offset = points[:, None] - center[:, :, None]
                kernel = sizes * np.maximum(radius[..., None] ** 2 - (offset * offset).sum(axis=-1), 0)
                total = kernel.sum(axis=-1)
                missed += np.where(total > 0, 0, portion)
                deposited += kernel / np.where(total > 0, total, 1)[..., None] * portion[..., None]
        left = stop
    return missed, deposited


def _capacity(curve, active, mass, ids, knots, specific_heat):
    lower = np.maximum(curve.segment[active], 0)
    upper = np.minimum(lower + 1, specific_heat.shape[1] - 1)
    delta = curve.particle_temperature[active] - knots[ids, lower]
    span = knots[ids, upper] - knots[ids, lower]
    fraction = np.divide(np.maximum(delta, 0), span, out=np.zeros_like(delta), where=span > 0)
    capacity = np.zeros_like(mass)
    local = specific_heat[ids, lower]
    capacity[active] = mass[active] * (local + fraction * (specific_heat[ids, upper] - local))
    return capacity


def run(position, mass, volume, material, valid, enthalpy, node_index, weight, neighbor_valid,
        knot_temperature, specific_heat, reference_temperature, reference_enthalpy, grid_shape,
        conductance, substep_dt, start, end, radius, power, material_mask, *, on_time=0, off_time=None,
        enabled=True, origin=0, spacing=1, fixed=None, fixed_temperature=None) -> SourceBoundaryPath:
    """Advance total particle enthalpy (J); pass particle_enthalpy to the next frame.

    Particle and source fields are (env, particle) and (env, source), with trailing
    xyz, slot or material axes. Start/end span the entire frame. Source windows
    are seconds from frame start. Split at Cartesian node planes and integrate
    each live piece by four midpoints. Times are (round,) or (env, round).
    Tables follow mpm_heat_capacity_curve; fixed targets are (env, node), z fast.
    Positive heat enters the system. input_heat counts only absorbed energy.
    After the five frame fields, outputs insert a round axis after environment.
    A supported particle whose position or enthalpy is not finite takes no part:
    it keeps its enthalpy and takes no source, conduction or thermostat heat; its
    temperature is recovered from that enthalpy (NaN when it is not finite).
    """
    dtype = mass.dtype
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype for field in (position, volume, enthalpy, weight, start, end, radius, power)):
        raise TypeError('expected common float32 or float64 precision')
    if (mass.ndim != 2 or position.shape != (*mass.shape, 3)
            or any(field.shape != mass.shape for field in (volume, material, valid, enthalpy))
            or weight.ndim != 3 or weight.shape[:2] != mass.shape
            or not node_index.shape == weight.shape == neighbor_valid.shape):
        raise ValueError('inconsistent particle or stencil shapes')
    if (power.ndim != 2 or len(power) != len(mass) or radius.shape != power.shape
            or start.shape != (*power.shape, 3) or end.shape != start.shape
            or material_mask.shape != (*power.shape, len(knot_temperature))):
        raise ValueError('inconsistent source shapes')
    enabled = np.broadcast_to(enabled, power.shape)
    if (any(mask.dtype != np.bool_ for mask in (valid, neighbor_valid, enabled, material_mask))
            or material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu'):
        raise TypeError('expected boolean masks and integer indices')
    shape = np.asarray(grid_shape)
    if shape.shape != (3,) or shape.dtype.kind not in 'iu' or np.any(shape < 0):
        raise ValueError('expected three nonnegative grid sizes')
    shape = tuple(map(int, shape))
    origin, spacing, conductance = (np.broadcast_to(np.asarray(value, dtype), (3,))
                                    for value in (origin, spacing, conductance))
    if (not np.isfinite((origin, spacing, conductance)).all() or np.any(spacing <= 0)
            or np.any(conductance < 0)):
        raise ValueError('invalid grid geometry or conductance')
    times = np.asarray(substep_dt, dtype)
    if times.ndim not in (1, 2) or not times.shape[-1]:
        raise ValueError('expected a nonempty schedule')
    times = np.broadcast_to(times, (len(mass), times.shape[-1]))
    stops = times.cumsum(axis=1)
    duration = stops[:, -1:]
    if np.any(times < 0) or np.any(duration <= 0) or not np.isfinite(duration).all():
        raise ValueError('invalid substep durations')
    on = np.broadcast_to(np.asarray(on_time, dtype), power.shape)
    off = np.broadcast_to(duration if off_time is None else np.asarray(off_time, dtype), power.shape)
    if (any(not np.isfinite(field[enabled]).all() for field in (start, end, radius, power, on, off))
            or np.any(radius[enabled] <= 0) or np.any(on[enabled] > off[enabled])):
        raise ValueError('invalid source or time window')
    start = np.where(enabled[..., None], start, 0)
    velocity = (np.where(enabled[..., None], end, 0) - start) / duration[..., None]
    radius, power, on, off = (np.where(enabled, field, 0) for field in (radius, power, on, off))
    planes = []
    for axis, count in enumerate(shape):
        coord = origin[axis] + spacing[axis] * np.arange(count, dtype=dtype)
        speed = velocity[..., axis, None]
        distance = coord - start[..., axis, None]
        planes.append(np.divide(distance, speed, out=np.zeros_like(distance), where=speed != 0))
    crossings = np.concatenate(planes, axis=-1)

    supported = valid & (mass > 0) & (volume > 0)
    if any(not np.isfinite(field[supported]).all() for field in (mass, volume)):
        raise ValueError('nonfinite active particle')
    if np.any(material[supported] < 0) or np.any(material[supported] >= len(knot_temperature)):
        raise IndexError('material outside table')
    finite = np.isfinite(enthalpy)
    # recovered: the particles whose temperature is recovered from their enthalpy; active: those that take heat
    recovered = supported & finite
    active = recovered & np.isfinite(position).all(axis=-1)
    rows, columns = np.nonzero(active)
    ids = material[active]
    sizes = np.zeros((*power.shape, mass.shape[1]), dtype)
    sizes[rows, :, columns] = material_mask[rows, :, ids] * volume[active, None]
    points = np.where(active[..., None], position, 0)
    slots = active[..., None] & neighbor_valid
    if not np.isfinite(weight[slots]).all():
        raise ValueError('nonfinite stencil weights')
    surviving = np.where(slots & (weight > 0), weight, 0)
    indices = np.nonzero(surviving)
    particles = indices[:2]
    nodes = indices[0], node_index[indices]
    if np.any(nodes[1] < 0) or np.any(nodes[1] >= prod(shape)):
        raise IndexError('active slot outside grid')
    share = surviving[indices] / surviving.sum(axis=-1)[particles]
    occupied = np.zeros((len(mass), prod(shape)), bool)
    occupied[nodes] = True
    if fixed is None and fixed_temperature is None:
        fixed = np.zeros_like(occupied)
        fixed_temperature = np.zeros(occupied.shape, dtype)
    if (fixed is None or fixed_temperature is None or fixed.shape != occupied.shape
            or fixed_temperature.shape != fixed.shape):
        raise ValueError('expected paired node constraints')
    if fixed.dtype != np.bool_ or fixed_temperature.dtype != dtype:
        raise TypeError('invalid constraint dtype')
    pinned = fixed & occupied
    clamp = pinned[nodes]
    selected = tuple(index[clamp] for index in particles)
    tables = knot_temperature, specific_heat, reference_temperature, reference_enthalpy
    target = fixed_temperature[nodes][clamp][None, :]
    goal = calorimetry(mass[selected][None, :], target, np.zeros_like(target), material[selected][None, :],
                       np.ones_like(target, bool), *tables).initial_energy[0]
    full = (surviving > 0).any(axis=-1)
    imposed = np.zeros_like(mass)
    imposed[selected] = target[0]
    np.logical_and.at(full, particles, clamp & (fixed_temperature[nodes] == imposed[particles]))
    imposed_energy = np.zeros_like(mass)
    imposed_energy[selected] = goal
    kinds = material[recovered]
    base = np.zeros_like(mass)
    base[recovered] = reference_temperature[kinds]
    baseline = np.zeros_like(mass)
    baseline[recovered] = mass[recovered] * reference_enthalpy[kinds]
    initial = np.where(recovered, enthalpy, 0)
    nonfinite = supported & ~finite
    state = initial.copy()
    records = []
    previous = np.zeros_like(duration)
    for interval, stop in zip(times.T, stops.T, strict=True):
        left = np.maximum(previous, on)
        previous = stop[:, None]
        right = np.maximum(left, np.minimum(previous, off))
        missed, deposited = _deposit(left, right, crossings, start, velocity, points, sizes, radius, power)
        state += deposited.sum(axis=1)
        curve = calorimetry(mass, base, state - baseline, material, active, *tables)
        temperature = curve.particle_temperature
        capacity = _capacity(curve, active, mass, ids, knot_temperature, specific_heat)
        amount = share * capacity[particles]
        total = np.zeros(occupied.shape, dtype)
        grid = np.zeros_like(total)
        np.add.at(total, nodes, amount)
        np.add.at(grid, nodes, amount * temperature[particles])
        np.divide(grid, total, out=grid, where=occupied)
        grid[pinned] = fixed_temperature[pinned]
        internal = _conduct(grid, occupied, shape, conductance, interval[:, None])
        received = amount / total[nodes] * internal[nodes]
        received[clamp] = share[clamp] * (goal - state[selected])
        reaction = np.zeros_like(grid)
        np.add.at(reaction, (nodes[0][clamp], nodes[1][clamp]), received[clamp])
        reaction[pinned] -= internal[pinned]
        change = np.zeros_like(state)
        np.add.at(change, particles, received)
        state += change
        state[full] = imposed_energy[full]
        final = calorimetry(mass, base, state - baseline, material, recovered, *tables).particle_temperature
        final[full] = imposed[full]
        final[nonfinite] = np.nan
        records.append((power * (right - left), missed, deposited, grid, internal, reaction,
                        np.where(active, state, enthalpy), final))
    steps = tuple(np.stack(values, axis=1) for values in zip(*records, strict=True))
    _, _, deposited, _, _, reaction, energies, _ = steps
    return SourceBoundaryPath(energies[:, -1].copy(), final, deposited.sum(axis=(1, 2, 3)),
                              reaction.sum(axis=(1, 2)), (state - initial).sum(axis=1), *steps)
