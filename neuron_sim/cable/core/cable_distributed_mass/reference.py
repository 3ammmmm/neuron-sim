"""Piecewise linear attachments on a material-coordinate cable chain."""

from typing import NamedTuple

import numpy as np


class CableDistributedMass(NamedTuple):
    coverage: np.ndarray
    segment_mass: np.ndarray
    mass_moment: np.ndarray
    attached_mass: np.ndarray
    node_mass: np.ndarray
    inv_mass: np.ndarray
    velocity: np.ndarray
    fixed_impulse: np.ndarray


def _integrate(arc, intervals):
    start, end, density_start, density_end = np.moveaxis(intervals[..., None, :], -1, 0)
    if np.any(end < start) or np.any(intervals[..., 2:] < 0):
        raise ValueError('expected ordered interval bounds and nonnegative densities')
    left, right = arc[:, None, :-1], arc[:, None, 1:]
    lower = np.clip(start, left, right)
    upper = np.clip(end, left, right)
    width = upper - lower
    length = np.where(end > start, end - start, 1)

    def density(point):
        point = np.where(width > 0, point, start)
        return density_start * ((end - point) / length) + density_end * ((point - start) / length)

    low, high = density(lower), density(upper)
    low_weight = width * (2 * low + high) / 6
    high_weight = width * (low + 2 * high) / 6
    mass = width * (low + high) / 2
    moment = lower * low_weight + upper * high_weight
    nodal = np.zeros((*mass.shape[:2], arc.shape[1]), dtype=arc.dtype)
    nodal[..., :-1] = ((right - lower) * low_weight + (right - upper) * high_weight) / (right - left)
    nodal[..., 1:] += ((lower - left) * low_weight + (upper - left) * high_weight) / (right - left)
    return width, mass, moment, nodal


def run(arc, base_mass, velocity, previous, current, velocity_in, velocity_out, fixed=False) -> CableDistributedMass:
    """Transfer attachments on the same strictly increasing material grid in both frames.

    Velocity (nenv, nnode, 3) sets precision. Arc, bare mass and fixed mask
    broadcast to (nenv, nnode). Each table (nenv, nslot, 4), optionally shared,
    holds [start, end, density_start, density_end]. Slots add independently;
    use equal bounds for an absent slot. Touching or missed segments add zero.
    Coverage length, mass and first moment about arc zero are per current
    (environment, slot, segment); other fields are per node.

    For each slot and node retain the common lumped mass. Gains arrive at
    velocity_in, losses leave at velocity_out (both broadcast to (nenv, nslot, 3)).
    Fixed nodes retain prescribed velocity; fixed_impulse acts on the cable.
    A free node left without mass must have no residual momentum.
    """
    dtype = velocity.dtype
    if velocity.ndim != 3 or velocity.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 velocity (nenv, nnode, 3)')
    shape = velocity.shape[:2]

    def field(value, target):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), target)
        if not np.isfinite(array).all():
            raise ValueError('expected finite values')
        return array

    arc = field(arc, shape)
    base_mass = field(base_mass, shape)
    fixed = np.broadcast_to(fixed, shape)
    if shape[1] < 2 or np.any(np.diff(arc, axis=1) <= 0):
        raise ValueError('expected strictly increasing material coordinates')
    if fixed.dtype != np.bool_ or np.any(base_mass < 0) or not np.isfinite(velocity).all():
        raise ValueError('expected boolean fixed, nonnegative base mass and finite velocity')
    tables = (np.asarray(previous), np.asarray(current))
    if any(table.ndim not in (2, 3) or table.shape[-1] != 4 for table in tables):
        raise ValueError('expected interval tables with four columns')
    slots = (shape[0], tables[0].shape[-2])
    if tables[1].shape[-2] != slots[1]:
        raise ValueError('expected matching attachment slots')
    old, new = (field(table, (*slots, 4)) for table in tables)
    incoming, outgoing = (field(speed, (*slots, 3)) for speed in (velocity_in, velocity_out))
    old_nodal = _integrate(arc, old)[-1]
    coverage, mass, moment, nodal = _integrate(arc, new)
    attached = nodal.sum(axis=1)
    node_mass = base_mass + attached
    delta = nodal - old_nodal
    carrier = np.where(delta[..., None] > 0, incoming[:, :, None], outgoing[:, :, None])
    impulse = (delta[..., None] * (carrier - velocity[:, None])).sum(axis=1)
    if np.any(~fixed & (node_mass == 0) & np.any(impulse != 0, axis=-1)):
        raise ValueError('massless free node cannot retain momentum')
    active = ~fixed & (node_mass > 0)
    inv_mass = np.divide(1, node_mass, out=np.zeros_like(node_mass), where=active)
    updated = velocity.copy()
    moving = active & np.any(impulse != 0, axis=-1)
    updated[moving] += impulse[moving] / node_mass[moving, None]
    reaction = np.where(fixed[..., None] & (impulse != 0), -impulse, 0)
    return CableDistributedMass(coverage, mass, moment, attached, node_mass, inv_mass, updated, reaction)
