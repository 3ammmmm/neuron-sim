"""Ordered sliding masses on frozen directed polylines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_slider_train.static import BINDING as BINDING
from neuron_sim.cable.supports.cable_sliding_mass.reference import _locate


class CableSliderTrain(NamedTuple):
    slider_id: np.ndarray
    arc_length: np.ndarray
    relative_speed: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    pair_impulse: np.ndarray
    constraint_impulse: np.ndarray
    node_impulse: np.ndarray
    at_endpoint: np.ndarray
    active_count: np.ndarray
    infeasible: np.ndarray
    order_rejected: np.ndarray
    spacing_error: np.ndarray


def _feasible(arc, fixed, total, gap):
    previous, origin = 0, arc.dtype.type(0)
    for index in np.flatnonzero(fixed):
        if arc[index] - origin < gap * int(index - previous):
            return False
        previous, origin = int(index), arc[index]
    return total - origin >= gap * (len(arc) - 1 - previous)


def _project(predicted, weight, total, gap, iterations):
    arc = predicted.copy()
    multiplier = np.zeros_like(arc)
    for _ in range(iterations):
        for left in range(len(arc) - 1):
            right = left + 1
            inverse = weight[left] + weight[right]
            if inverse == 0:
                continue
            deficit = gap - (arc[right] - arc[left])
            change = max(-multiplier[left], deficit / inverse)
            multiplier[left] += change
            arc[left] -= weight[left] * change
            arc[right] += weight[right] * change
        np.clip(arc, 0, total, out=arc)
    return arc, multiplier


def run(node_position, node_velocity, slider_id, arc_length, relative_speed, mass, min_spacing,
        dt, iterations, fixed=False, node_fixed=False, external_force=0) -> CableSliderTrain:
    """Advance (environment, slot) sliders; -1 means padding, ties use increasing ID.

    Use sliding-mass arc coordinates and right-owned knots. Spacing and positive dt
    broadcast to (nenv,); fixed pins a slider to its arc, node_fixed suppresses
    node transport but not loads. Pair impulses are nonnegative, stored on
    the left slider in original slot order. Net scalar constraint impulses
    include endpoint braking and pinning. The exit segment receives external
    impulse less the change in world momentum, including turns and transport.

    Infeasible rows and rows still inverted after the requested sweeps
    (order_rejected) retain clamped inputs without exchanging momentum.
    spacing_error is the worst shortfall in the returned state. Empty rows
    and collapsed cables emit no loads or valid segments.
    """
    if (node_position.ndim != 3 or node_position.shape[-1] != 3 or node_position.shape[1] < 2
            or node_velocity.shape != node_position.shape):
        raise ValueError('expected matching (nenv, nnode, 3) states with at least two nodes')
    dtype = node_position.dtype
    if dtype not in (np.float32, np.float64) or node_velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')
    ids = np.asarray(slider_id)
    nenv = len(node_position)
    if ids.ndim != 2 or len(ids) != nenv or ids.dtype.kind != 'i' or np.any(ids < -1):
        raise ValueError('expected signed (nenv, nslider) IDs >= -1')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    fixed = np.broadcast_to(fixed, ids.shape)
    node_fixed = np.broadcast_to(node_fixed, node_position.shape[:2])
    if fixed.dtype != np.bool_ or node_fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed masks')
    step, gap = (np.broadcast_to(np.asarray(value, dtype=dtype), (nenv,)) for value in (dt, min_spacing))
    if not np.all(np.isfinite(step) & (step > 0) & np.isfinite(gap) & (gap >= 0)):
        raise ValueError('expected finite positive dt and nonnegative spacing')
    active = ids >= 0
    arc, speed, mass = (np.broadcast_to(np.asarray(value, dtype=dtype), ids.shape)
                        for value in (arc_length, relative_speed, mass))
    force = np.broadcast_to(np.asarray(external_force, dtype=dtype), (*ids.shape, 3))
    if (not all(np.isfinite(value[active]).all() for value in (arc, speed, mass, force))
            or np.any(mass[active] <= 0) or not np.isfinite(node_position).all()
            or not np.isfinite(node_velocity).all()):
        raise ValueError('expected finite states and positive active masses')

    delta = np.diff(node_position, axis=1)
    length = np.hypot.reduce(delta, axis=-1)
    tangent = np.divide(delta, length[..., None], out=np.zeros_like(delta), where=length[..., None] > 0)
    prefix = np.zeros(node_position.shape[:2], dtype=dtype)
    np.cumsum(length, axis=1, out=prefix[:, 1:])
    total = prefix[:, -1:]
    start = np.where(active, np.clip(arc, 0, total), 0)
    initial = np.where(active & ~fixed & (total > 0), speed, 0)
    transport = np.where(node_fixed[..., None], 0, node_velocity)
    rows = np.arange(nenv)[:, None]

    def sample(coordinate, rate):
        edge, fraction = _locate(prefix, length, coordinate)
        direction = tangent[rows, edge]
        weight = fraction[..., None]
        motion = (1 - weight) * transport[rows, edge] + weight * transport[rows, edge + 1]
        return edge, fraction, direction, motion + rate[..., None] * direction

    _, _, direction, incoming = sample(start, initial)
    force = np.where(active[..., None], force, 0)
    mass = np.where(active, mass, 1)
    axial = np.sum(force * direction, axis=-1)
    trial = np.where(fixed, 0, initial + step[:, None] * axial / mass)
    predicted = start + step[:, None] * trial
    result = start.copy()
    rate = initial.copy()
    pair = np.zeros_like(start)
    count = active.sum(axis=1, dtype=np.int32)
    infeasible = np.zeros(nenv, dtype=bool)
    rejected = np.zeros(nenv, dtype=bool)
    error = np.zeros(nenv, dtype=dtype)
    for env in np.flatnonzero(count):
        slots = np.flatnonzero(active[env])
        keys = ids[env, slots]
        if np.unique(keys).size != len(keys):
            raise ValueError('duplicate slider identity')
        slots = slots[np.lexsort((keys, start[env, slots]))]
        index = env, slots
        limit = total[env, 0]
        error[env] = np.max(gap[env] - np.diff(start[index]), initial=0)
        infeasible[env] = not _feasible(start[index], fixed[index], limit, gap[env])
        if infeasible[env] or limit == 0:
            continue
        weight = np.where(fixed[index], 0, 1 / mass[index])
        projected, multiplier = _project(predicted[index], weight, limit, gap[env], iterations)
        separation = np.diff(projected)
        if np.any(separation < 0):
            rejected[env] = True
            continue
        error[env] = np.max(gap[env] - separation, initial=0)
        result[index] = projected
        pair[index] = multiplier / step[env]
        recovered = np.where(projected == predicted[index], trial[index], (projected - start[index]) / step[env])
        stop = ((projected == 0) & (recovered < 0)) | ((projected == limit) & (recovered > 0))
        rate[index] = np.where(stop, 0, recovered)

    edge, fraction, _, outgoing = sample(result, rate)
    valid = active & (total > 0)
    exchange = valid & ~(infeasible | rejected)[:, None]
    impulse = np.where(exchange, mass * (rate - initial) - step[:, None] * axial, 0)
    load = step[:, None, None] * force - mass[..., None] * (outgoing - incoming)
    load = np.where(exchange[..., None], load, 0)
    node_impulse = np.zeros_like(node_position)
    weight = fraction[..., None]
    np.add.at(node_impulse, (rows, edge), (1 - weight) * load)
    np.add.at(node_impulse, (rows, edge + 1), weight * load)
    point = (1 - weight) * node_position[rows, edge] + weight * node_position[rows, edge + 1]
    point = np.where(active[..., None], point, 0)
    outgoing = np.where(valid[..., None], outgoing, 0)
    endpoint = valid & ((result == 0) | (result == total))
    return CableSliderTrain(ids.copy(), result, rate, np.where(valid, edge, -1), np.where(valid, fraction, 0),
                            point, outgoing, pair, impulse, node_impulse, endpoint, count, infeasible, rejected, error)
