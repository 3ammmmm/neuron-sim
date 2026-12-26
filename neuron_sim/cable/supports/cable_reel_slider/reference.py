"""Material tracking and impulse exchange on a prescribed reeled chain."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_reel_slider.static import BINDING as BINDING


class CableReelSlider(NamedTuple):
    length: np.ndarray
    actual_change: np.ndarray
    active: np.ndarray
    released: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    cable_velocity: np.ndarray
    arc_length: np.ndarray
    relative_speed: np.ndarray
    next_segment: np.ndarray
    next_fraction: np.ndarray
    slider_position: np.ndarray
    slider_velocity: np.ndarray
    stopped: np.ndarray
    node_impulse: np.ndarray
    fixed_impulse: np.ndarray
    support_impulse: np.ndarray


def run(material, position, velocity, length, reel_speed, arc_length, relative_speed,
        slider_velocity, mass, external_force, dt, fixed=False) -> CableReelSlider:
    """Advance one cable per environment, positive reel speed paying out at the high end.

    material (env, node) contains increasing absolute marks for full payout.
    position and velocity (env, node, 3) describe the prescribed *new* geometry:
    the first mark at or above the cut is the actual tip, later slots unused.
    The grid may change between calls. Feed back length (env,), arc_length,
    relative_speed (env, slider) and slider_velocity (..., 3), never segment IDs.
    dt is positive, scalar or (env,). Speed and travel are in spatial units;
    material interpolation need not be isometric. Internal knots belong right.

    Wound sliders park at rest at the tip, retaining their material address.
    A zero span parks all sliders. A collapsed entry edge carries but cannot
    slide a mass. Impulses are received by free nodes, fixed nodes and the
    reel/end supports (per slider), respectively; these are disjoint. The
    support takes capture, entrainment on release, and outward stop impulses.
    External force acts for the whole step, including while parked.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1] < 2:
        raise ValueError('expected position (env, node, 3)')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype or velocity.shape != position.shape:
        raise ValueError('expected matching float32 or float64 node states')
    batch = position.shape[:1]
    nodes = position.shape[:2]
    sliders = np.shape(arc_length)
    if len(sliders) != 2 or sliders[:1] != batch:
        raise ValueError('expected arc_length (env, slider)')

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.isfinite(array).all():
            raise ValueError('expected finite input')
        return array

    marks = field(material, nodes)
    length, reel_speed, dt = (field(value, batch) for value in (length, reel_speed, dt))
    arc, speed, mass = (field(value, sliders) for value in (arc_length, relative_speed, mass))
    world, force = (field(value, (*sliders, 3)) for value in (slider_velocity, external_force))
    fixed = np.broadcast_to(fixed, nodes)
    capacity = marks[:, -1] - marks[:, 0]
    if fixed.dtype != np.bool_ or np.any(dt <= 0) or np.any(mass <= 0):
        raise ValueError('expected boolean fixed and positive dt and mass')
    if np.any(np.diff(marks, axis=1) <= 0) or np.any((length < 0) | (length > capacity)):
        raise ValueError('invalid material grid or length')
    if np.any((arc < marks[:, :1]) | (arc > marks[:, -1:])):
        raise ValueError('slider outside material grid')

    available = np.clip(length + reel_speed * dt, 0, capacity)
    end = np.where(available == capacity, marks[:, -1], marks[:, 0] + available)
    old_end = np.where(length == capacity, marks[:, -1], marks[:, 0] + length)
    active = (arc <= end[:, None]) & (end[:, None] > marks[:, :1])
    released = active & ((arc > old_end[:, None]) | (length[:, None] == 0))
    grid = np.minimum(marks, end[:, None])
    span = np.diff(grid, axis=1)
    delta = np.where((span > 0)[..., None], np.diff(position, axis=1), 0)
    distance = np.linalg.norm(delta, axis=-1)
    tangent = np.divide(delta, distance[..., None], out=np.zeros_like(delta), where=distance[..., None] > 0)
    prefix = np.zeros_like(grid)
    np.cumsum(distance, axis=1, out=prefix[:, 1:])
    env = np.arange(len(position))[:, None]
    tip = np.count_nonzero(span, axis=1)[:, None]
    transport = np.where(fixed[..., None], 0, velocity)

    def locate(address):
        edge = np.empty(sliders, np.int32)
        for row, knots in enumerate(grid):
            edge[row] = np.searchsorted(knots, address[row], side='right') - 1
        edge = np.where(active, np.minimum(edge, tip - 1), 0).astype(np.int32)
        width = span[env, edge]
        weight = np.divide(address - grid[env, edge], width, out=np.zeros_like(arc), where=active)
        return edge, weight

    def sample(values, edge, weight):
        return (1 - weight[..., None]) * values[env, edge] + weight[..., None] * values[env, edge + 1]

    entry, weight = locate(arc)
    direction = np.where(active[..., None], tangent[env, entry], 0)
    cable = np.where(active[..., None], sample(transport, entry, weight), 0)
    speed = np.where(active & ~released & (distance[env, entry] > 0), speed, 0)
    trial = speed + dt[:, None] * np.sum(direction * force, axis=-1) / mass
    target = prefix[env, entry] + weight * distance[env, entry] + dt[:, None] * trial
    stopped = ((trial < 0) & (target <= 0)) | ((trial > 0) & (target >= prefix[:, -1:]))
    address = arc.copy()
    exit_edge, fraction = entry.copy(), weight.copy()
    for row, path in enumerate(prefix):
        moving = (trial[row] != 0) & ~stopped[row]
        travel = target[row, moving]
        slot = np.searchsorted(path, travel, side='right') - 1
        local = (travel - path[slot]) / distance[row, slot]
        exit_edge[row, moving] = slot
        fraction[row, moving] = local
        address[row, moving] = grid[row, slot] + local * span[row, slot]
    stopped |= ((trial < 0) & (address <= marks[:, :1])) | ((trial > 0) & (address >= end[:, None]))
    address = np.where(stopped, np.where(trial > 0, end[:, None], marks[:, :1]), address)
    exit_edge[stopped] = np.where(trial > 0, tip - 1, 0)[stopped]
    fraction[stopped] = trial[stopped] > 0
    exit_direction = tangent[env, exit_edge]
    point = np.where(active[..., None], sample(position, exit_edge, fraction), position[env, tip])
    next_speed = np.where(stopped, 0, trial)
    exit_cable = np.where(active[..., None], sample(transport, exit_edge, fraction), 0)
    next_world = exit_cable + next_speed[..., None] * exit_direction

    inertia = mass[..., None]
    applied = dt[:, None, None] * force
    pickup = inertia * (world - cable - speed[..., None] * direction)
    support = np.where(active[..., None], np.where(released[..., None], pickup, 0), inertia * world + applied)
    support += (mass * np.where(stopped, trial, 0))[..., None] * exit_direction
    normal = applied - np.sum(applied * direction, axis=-1, keepdims=True) * direction
    entry_load = np.where(active[..., None], normal + np.where(released[..., None], 0, pickup), 0)
    turn = inertia * (cable - exit_cable + trial[..., None] * (direction - exit_direction))
    impulse = np.zeros_like(position)
    for edge, ratio, load in ((entry, weight, entry_load), (exit_edge, fraction, turn)):
        np.add.at(impulse, (env, edge), (1 - ratio[..., None]) * load)
        np.add.at(impulse, (env, edge + 1), ratio[..., None] * load)
    return CableReelSlider(available, available - length, active, released, np.where(active, entry, -1), weight,
                           cable, address, next_speed, np.where(active, exit_edge, -1), fraction, point, next_world,
                           stopped, np.where(fixed[..., None], 0, impulse), np.where(fixed[..., None], impulse, 0),
                           support)
