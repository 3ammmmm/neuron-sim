"""Frictionless sliding masses on a prescribed, ordered cable polyline."""

from typing import NamedTuple

import numpy as np


class SlidingMass(NamedTuple):
    segment: np.ndarray
    fraction: np.ndarray
    cable_velocity: np.ndarray
    acceleration: np.ndarray
    arc_length: np.ndarray
    relative_speed: np.ndarray
    next_segment: np.ndarray
    next_fraction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    stopped: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    stop_force: np.ndarray
    node_force: np.ndarray


def _locate(prefix, length, arc):
    segment = np.full(arc.shape, -1, dtype=np.int32)
    fraction = np.zeros_like(arc)
    for env, lengths in enumerate(length):
        valid = np.flatnonzero(lengths > 0)
        if not valid.size:
            continue
        ends = prefix[env, valid + 1]
        index = np.searchsorted(ends, arc[env], side='right')
        edge = valid[np.minimum(index, valid.size - 1)]
        segment[env] = edge
        local = (arc[env] - prefix[env, edge]) / lengths[edge]
        fraction[env] = np.where(arc[env] == ends[-1], 1, np.clip(local, 0, 1))
    return segment, fraction


def run(position, velocity, arc_length, relative_speed, mass, external_force, dt, fixed=False) -> SlidingMass:
    """Step independent masses on one frozen (nenv, nnode, 3) chain per environment.

    Arc length is (nenv, nmass); speed, positive mass and nonnegative dt
    broadcast to that shape, force to its vector shape. Fixed nodes have
    zero transport velocity but retain loads. Interior knots own the next
    nonempty segment. A collapsed chain has segment -1 and no response.

    Entry segment, fraction and cable velocity define the force sample.
    The normal load goes to its two nodes. Semi-implicit arc motion carries
    signed speed around corners without modelling bend impulses. A hard
    stop transfers the lost tangential momentum per step to the exit end.
    Position and world velocity are sampled at the updated arc coordinate.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or position.shape[1] < 2 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states with at least two nodes')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    arc = np.asarray(arc_length, dtype=dtype)
    if arc.ndim != 2 or len(arc) != len(position):
        raise ValueError('expected arc_length of shape (nenv, nmass)')
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    speed, mass, dt = (np.broadcast_to(np.asarray(value, dtype=dtype), arc.shape)
                       for value in (relative_speed, mass, dt))
    if not np.all(mass > 0) or not np.all(dt >= 0):
        raise ValueError('expected positive mass and nonnegative dt')
    force = np.broadcast_to(np.asarray(external_force, dtype=dtype), (*arc.shape, 3))
    delta = np.diff(position, axis=1)
    length = np.hypot.reduce(delta, axis=-1)
    tangent = np.divide(delta, length[..., None], out=np.zeros_like(delta), where=length[..., None] > 0)
    prefix = np.zeros(position.shape[:2], dtype=dtype)
    np.cumsum(length, axis=1, out=prefix[:, 1:])
    total = prefix[:, -1:]
    arc = np.clip(arc, 0, total)
    segment, fraction = _locate(prefix, length, arc)
    env = np.arange(len(position))[:, None]
    direction = tangent[env, segment]
    axial = np.sum(force * direction, axis=-1)
    acceleration = axial / mass
    trial = np.where(segment >= 0, speed + dt * acceleration, 0)
    arc = np.clip(arc + dt * trial, 0, total)
    stopped = (dt > 0) & (((arc == 0) & (trial < 0)) | ((arc == total) & (trial > 0)))
    speed = np.where(stopped, 0, trial)
    next_segment, next_fraction = _locate(prefix, length, arc)
    exit_direction = tangent[env, next_segment]

    normal = np.where((segment >= 0)[..., None], force - axial[..., None] * direction, 0)
    force_start = (1 - fraction[..., None]) * normal
    force_end = fraction[..., None] * normal
    impulse_rate = np.divide(mass * trial, dt, out=np.zeros_like(arc), where=stopped)
    stop_force = impulse_rate[..., None] * exit_direction
    node_force = np.zeros_like(position)
    np.add.at(node_force, (env, segment), force_start)
    np.add.at(node_force, (env, segment + 1), force_end)
    np.add.at(node_force, (env, next_segment + (trial > 0)), stop_force)

    def interpolate(values, edge, weight):
        return (1 - weight[..., None]) * values[env, edge] + weight[..., None] * values[env, edge + 1]

    transport = np.where(fixed[..., None] | (total == 0)[..., None], 0, velocity)
    cable_velocity = interpolate(transport, segment, fraction)
    point = interpolate(position, next_segment, next_fraction)
    world = interpolate(transport, next_segment, next_fraction) + speed[..., None] * exit_direction
    return SlidingMass(segment, fraction, cable_velocity, acceleration, arc, speed, next_segment, next_fraction,
                       point, world, stopped, force_start, force_end, stop_force, node_force)
