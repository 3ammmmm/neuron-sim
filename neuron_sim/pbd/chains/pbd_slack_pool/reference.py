"""Unilateral XPBD projection for polylines sharing one slack budget."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.chains.pbd_arc_transmission.reference import _topology
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class SlackPoolStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    allocation: np.ndarray
    remaining: np.ndarray
    released: np.ndarray


def _allocate(demand, lower, upper, weight, budget):
    """Solve sum(clip(demand - price / weight, lower, upper)) <= budget."""
    result = np.clip(demand, lower, upper)
    for env in np.flatnonzero(result.sum(axis=1) > budget):
        need, floor, cap, cost = (field[env] for field in (demand, lower, upper, weight))
        if floor.sum() == budget[env]:
            result[env] = floor
            continue
        enter = (need - cap) * cost
        leave = (need - floor) * cost
        breaks = np.sort(np.concatenate((enter, leave)))
        left, right = 0, len(breaks) - 1
        while left < right:
            middle = (left + right) // 2
            price = breaks[middle]
            trial = np.where(price >= leave, floor, np.where(price <= enter, cap, need - price / cost))
            if trial.sum() > budget[env]:
                left = middle + 1
            else:
                right = middle
        stop = breaks[left]
        free = (enter < stop) & (leave >= stop)
        at_stop = np.where(free, floor + (leave - stop) / cost, np.where(enter >= stop, cap, floor))
        offset = (budget[env] - at_stop.sum()) / (1 / cost[free]).sum()
        at_stop[free] += offset / cost[free]
        result[env] = np.clip(at_stop, floor, result[env])
    return result


def pbd_slack_pool(timestep, position, velocity, acceleration, inv_mass, rest_length, lower, upper,
                   weight, budget, compliance, paths, valid, branch_valid, iterations) -> SlackPoolStep:
    """Advance one pool per environment with shared, variable-length particle paths.

    Branch parameters (E,B) minimize sum(weight * (allocation - demand)**2)
    subject to bounds and a total cap (E,). Demand is positive stretch above
    rest length. Disabled paths and paths touching padding reserve nothing.
    Each round projects the sum of positive unmet stretches with one multiplier
    and compliance (E,). Allocation and release bits describe the final geometry,
    including for zero rounds. Disabled and fully covered branches are released.
    """
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=position.dtype)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    prediction = pbd_predict(dt, position, velocity, np.where(inv_mass > 0, 1, inv_mass),
                             acceleration, (0, 0, 0), valid)
    if not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite inverse masses')
    paths = [np.asarray(path) for path in paths]
    shape = (len(position), len(paths))
    fields = (rest_length, lower, upper, weight)
    if any(field.shape != shape for field in (*fields, branch_valid)):
        raise ValueError('expected (E,B) branch arrays')
    if budget.shape != shape[:1] or compliance.shape != budget.shape:
        raise ValueError('expected (E,) pool arrays')
    if branch_valid.dtype != np.bool_ or any(field.dtype != position.dtype for field in (*fields, budget, compliance)):
        raise TypeError('expected boolean validity and matching particle precision')
    enabled = branch_valid.copy()
    for branch, path in enumerate(paths):
        if (path.ndim != 1 or path.size < 2 or path.dtype.kind not in 'iu'
                or np.any(path < 0) or np.any(path >= position.shape[1])):
            raise ValueError('expected paths of at least two in-range particle indices')
        enabled[:, branch] &= valid[:, path].all(axis=1)
    rest_length, lower, upper, weight = (np.where(enabled, field, 0) for field in fields)
    weight = np.where(enabled, weight, 1)
    if (any(not np.isfinite(field).all() for field in (rest_length, lower, upper, weight, budget, compliance))
            or np.any(rest_length < 0) or np.any(lower < 0) or np.any(upper < lower) or np.any(weight <= 0)
            or np.any(compliance < 0) or np.any(budget < lower.sum(axis=1))):
        raise ValueError('expected finite feasible bounds, nonnegative lengths and compliance, positive weights')

    projected = prediction.predicted_position.copy()
    multiplier = np.zeros_like(budget)
    alpha = compliance / (dt * dt)
    masses = np.where(valid, inv_mass, 0)
    if paths:
        edges, counts = _topology([path.astype(np.intp) for path in paths], position.dtype)
        start, end = edges.T
    else:
        start = end = np.array([], dtype=np.intp)
        counts = np.empty((0, 0), dtype=position.dtype)
    for turn in range(iterations + 1):
        delta = projected[:, end] - projected[:, start]
        length = np.hypot.reduce(delta, axis=-1)
        demand = np.where(enabled, np.maximum(length @ counts.T - rest_length, 0), 0)
        allocation = _allocate(demand, lower, upper, weight, budget)
        released = demand <= allocation
        if turn == iterations:
            break
        excess = np.maximum(demand - allocation, 0).sum(axis=1)
        direction = delta / np.where(length > 0, length, 1)[..., None]
        load = ((~released) @ counts)[..., None] * direction
        gradient = np.zeros_like(projected)
        np.subtract.at(gradient, (slice(None), start), load)
        np.add.at(gradient, (slice(None), end), load)
        response = np.sum(masses * np.sum(gradient**2, axis=-1), axis=1)
        multiplier[excess == 0] = 0
        change = np.zeros_like(budget)
        np.divide(-excess - alpha * multiplier, response + alpha, out=change, where=response > 0)
        multiplier += change
        correction = (masses * change[:, None])[..., None] * gradient
        np.add(projected, correction, out=projected, where=correction != 0)
    remaining = np.maximum(budget - allocation.sum(axis=1), 0)
    recovered = pbd_velocity_recovery(dt, position, projected, inv_mass, valid)
    return SlackPoolStep(prediction.predicted_position, projected, recovered, multiplier,
                         allocation, remaining, released)
