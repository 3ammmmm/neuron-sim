"""Small SPH trajectories from directed all-pairs sums, without a neighbor cache."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class State:
    """Particle fields have axes (environment, slot[, xyz]); IDs survive reordering."""

    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    valid: np.ndarray
    particle_id: np.ndarray
    crossings: np.ndarray


@dataclass(frozen=True)
class Wall:
    """One prescribed translating wall per environment, with fixed sample masses."""

    pos: np.ndarray
    mass: np.ndarray
    vel: np.ndarray


@dataclass(frozen=True)
class Frame:
    entry: State
    neighbors: np.ndarray
    density: np.ndarray
    pressure: np.ndarray
    pressure_pair: np.ndarray
    viscous_pair: np.ndarray
    force: np.ndarray
    applied: np.ndarray
    wall: Wall | None
    wall_neighbors: np.ndarray
    wall_force: np.ndarray
    reaction: np.ndarray
    exit: State


def _wrap(pos, active, periods, crossings):
    """Zero-origin box, zero period denotes a free axis."""
    result = pos.copy()
    turns = crossings.copy()
    for axis in np.flatnonzero(periods):
        coord = result[..., axis]
        width = periods[axis]
        count = np.floor(coord[active] / width).astype(np.int64)
        coord[active] -= count.astype(pos.dtype) * width
        turns[..., axis][active] += count
    return result, turns


def _sum(terms):
    total = np.zeros(terms.shape[:2] + terms.shape[3:], terms.dtype)
    for slot in range(terms.shape[2]):
        total += terms[:, :, slot]
    return total


def sph_cycle_reference(initial, steps, *, smoothing_length, reference_density, pressure_coefficient,
                        viscosity, dt, external_force=0, periods=(0, 0, 0), wall=None):
    """Yield entry diagnostics and semi-implicit exits, feeding back only reference state.

    Pair arrays (E,N,N,3) give force on the row from the column. Self is
    included only in density. Wall forces (E,N,B,3) act on fluid particles.
    Material and external fields broadcast to mass and pos respectively.
    """
    real = initial.pos.dtype.type
    radius = real(smoothing_length)
    squared = radius * radius
    scale = real(315 / (64 * np.pi)) / (squared * radius)
    laplace = real(45 / np.pi) / radius**6
    periods = np.asarray(periods, dtype=real)
    step = np.broadcast_to(np.asarray(dt, dtype=real), (len(initial.pos),))[:, None, None]
    active = initial.valid & np.isfinite(initial.mass) & (initial.mass > 0)
    mass = np.where(active, initial.mass, 0)
    applied = np.where(active[..., None], np.asarray(external_force, dtype=real), 0)
    size = mass.shape[1]
    state = initial
    for _ in range(steps):
        pos, crossings = _wrap(state.pos, active, periods, state.crossings)
        entry = replace(state, pos=pos, crossings=crossings)
        coords = np.where(active[..., None], pos, 0)
        velocity = np.where(active[..., None], state.vel, 0)
        sources = coords if wall is None else np.concatenate((coords, wall.pos), axis=1)
        source_mass = mass if wall is None else np.concatenate((mass, wall.mass), axis=1)
        delta = coords[:, :, None] - sources[:, None]
        for axis in np.flatnonzero(periods):
            component = delta[..., axis]
            width = periods[axis]
            component[component > width / 2] -= width
            component[component < -width / 2] += width
        distance2 = (delta * delta).sum(axis=-1)
        inside = active[:, :, None] & (source_mass[:, None] > 0) & (distance2 < squared)
        base = np.where(inside, 1 - distance2 / squared, 0)
        weight = scale * (base * base * base)
        terms = weight * source_mass[:, None]
        density = _sum(np.sort(terms[:, :, :size], axis=2)) + _sum(terms[:, :, size:])
        pressure = np.where(active, real(pressure_coefficient) * (density - real(reference_density)), 0)
        rho = np.where(active, density, 1)
        energy = pressure / (rho * rho)
        volume = mass / rho
        neighbors = inside[:, :, :size] & ~np.eye(size, dtype=bool)
        radial = base[:, :, :size]
        grad = ((-6 * scale / squared) * (radial * radial))[..., None] * delta[:, :, :size]
        strength = -mass[:, :, None] * mass[:, None] * (energy[:, :, None] + energy[:, None])
        normal = strength[..., None] * grad
        kernel = np.where(inside, laplace * (radius - np.sqrt(distance2)), 0)
        drag = real(viscosity) * (volume[:, :, None] * volume[:, None]) * kernel[:, :, :size]
        viscous = drag[..., None] * (velocity[:, None] - velocity[:, :, None])
        force = _sum(normal) + _sum(viscous)
        wall_force = np.zeros_like(delta[:, :, size:])
        if wall is not None:
            radial = base[:, :, size:]
            gradient = (-6 * scale / squared * radial * radial)[..., None] * delta[:, :, size:]
            mirror = 2 * pressure / (rho * rho)
            strength = -mass[:, :, None] * wall.mass[:, None] * mirror[:, :, None]
            drag = real(viscosity) * (volume[:, :, None] * (wall.mass[:, None] / rho[:, :, None]))
            slip = wall.vel[:, None] - velocity[:, :, None]
            wall_force = strength[..., None] * gradient + (drag * kernel[:, :, size:])[..., None] * slip
        reaction = -wall_force.sum(axis=(1, 2))
        total = force + _sum(wall_force) + applied
        vel = np.where(active[..., None], velocity + step * (total / np.where(active, mass, 1)[..., None]), state.vel)
        moved = np.where(active[..., None], pos + step * vel, pos)
        moved, crossings = _wrap(moved, active, periods, crossings)
        state = replace(state, pos=moved, vel=vel, crossings=crossings)
        yield Frame(entry, neighbors, density, pressure, normal, viscous, force, applied,
                    wall, inside[:, :, size:], wall_force, reaction, state)
        if wall is not None:
            wall = replace(wall, pos=wall.pos + step * wall.vel)
