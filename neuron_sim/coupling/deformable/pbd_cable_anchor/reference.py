"""Ordered XPBD projection of particles onto material points of a cable."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.pbd_cable_anchor.static import BINDING as BINDING
from neuron_sim.coupling.deformable.cable_pbd_binding.reference import Nodes as Nodes
from neuron_sim.pbd.core.pbd_predict.reference import pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery.reference import pbd_velocity_recovery


class Side(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    reaction: np.ndarray


class History(NamedTuple):
    dt: np.floating
    particle: np.ndarray
    segment: np.ndarray
    interval: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray


class AnchorStep(NamedTuple):
    pbd: Side
    cable: Side
    segment: np.ndarray
    weights: np.ndarray
    effective_inv_mass: np.ndarray
    initial_multiplier: np.ndarray
    history: History


def _locate(material, valid, arc_length, enabled):
    segment = np.full(enabled.shape, -1, np.intp)
    weights = np.zeros((*enabled.shape, 2), material.dtype)
    interval = np.zeros_like(weights)
    for env, grid in enumerate(material):
        slots = np.flatnonzero(valid[env])
        if len(slots) < 2:
            continue
        knots = grid[slots]
        reverse = knots[-1] < knots[0]
        if reverse:
            knots = -knots
        spans = np.diff(knots)
        if not np.isfinite(knots).all() or np.any(spans < 0):
            raise ValueError('expected monotone finite material coordinates')
        edges = np.flatnonzero(spans > 0)
        if not len(edges):
            continue
        arc = -arc_length[env] if reverse else arc_length[env]
        rows = np.flatnonzero(enabled[env] & (arc >= knots[0]) & (arc <= knots[-1]))
        index = np.searchsorted(knots[edges], arc[rows], side='right') - 1
        left = edges[index]
        adjacent = slots[left + 1] == slots[left] + 1
        rows, left = rows[adjacent], left[adjacent]
        start = slots[left]
        fraction = (arc[rows] - knots[left]) / spans[left]
        segment[env, rows] = start
        weights[env, rows] = np.stack((1 - fraction, fraction), axis=-1)
        interval[env, rows] = np.stack((grid[start], grid[start + 1]), axis=-1)
    return segment, weights, interval


def run(pbd: Nodes, cable: Nodes, material, particle, arc_length, compliance, constraint_valid,
        dt, iterations, history: History | None = None) -> AnchorStep:
    """Advance (E,N,3) nodes and (E,C) anchors, in shared particle (C,) order.

    Material (E,Nc) is absolute, monotone in either direction. Interior knots
    select the next nonzero span, the end selects the last. No extrapolation
    or bridging invalid slots. Effective inverse mass is cable-side only.
    Stable environment, anchor and node slots are required for warm starts.
    Within a span, sliding preserves force; changing span, particle, interval
    or compliance, losing response or taking zero sweeps clears the binding.
    The vector gap is particle minus interpolated cable position.
    """
    dtype = pbd.position.dtype
    step = np.asarray(dt, dtype=dtype)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive scalar dt')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if (particle.ndim != 1 or particle.dtype.kind not in 'iu' or np.any(particle < 0)
            or np.any(particle >= pbd.position.shape[1])):
        raise ValueError('expected valid particle indices')
    shape = (len(pbd.position), len(particle))
    if (material.ndim != 2 or material.shape != cable.inv_mass.shape or len(material) != shape[0]
            or material.shape[1] < 2
            or any(field.shape != shape for field in (arc_length, compliance, constraint_valid))):
        raise ValueError('incompatible node or anchor dimensions')
    if constraint_valid.dtype != np.bool_ or any(field.dtype != dtype for field in (
            cable.position, material, arc_length, compliance)):
        raise TypeError('expected matching precision and boolean mask')
    predictions = []
    for nodes in (pbd, cable):
        predictions.append(pbd_predict(step, nodes.position, nodes.velocity, nodes.inv_mass,
                                       nodes.force, (0, 0, 0), nodes.valid))
        if not np.isfinite(nodes.inv_mass[nodes.valid]).all():
            raise ValueError('expected finite inverse masses')
    enabled = constraint_valid & pbd.valid[:, particle]
    if np.any(compliance[enabled] < 0) or not np.isfinite(compliance[enabled]).all():
        raise ValueError('expected finite nonnegative compliance')
    segment, weights, interval = _locate(material, cable.valid, arc_length, enabled)
    batch = np.arange(shape[0])[:, None]
    start = np.maximum(segment, 0)
    ends = start[..., None] + np.arange(2)
    inverse = np.where(cable.valid, cable.inv_mass, 0)[batch[..., None], ends]
    mobility = weights * inverse
    effective = (weights * mobility).sum(axis=-1)
    response = effective + np.where(enabled, pbd.inv_mass[:, particle], 0)
    active = (segment >= 0) & (response > 0) & (iterations > 0)
    alpha = np.zeros_like(compliance)
    alpha[active] = compliance[active] / (step * step)
    initial = np.zeros((*shape, 3), dtype)
    if history is not None:
        old_step = np.asarray(history.dt, dtype=dtype)
        if (old_step.ndim or not np.isfinite(old_step) or old_step <= 0
                or history.valid.shape != shape or history.valid.dtype != np.bool_
                or history.segment.shape != shape or history.particle.shape != particle.shape
                or history.interval.shape != interval.shape or history.compliance.shape != shape
                or history.multiplier.shape != initial.shape or history.multiplier.dtype != dtype
                or not np.isfinite(history.multiplier[history.valid]).all()):
            raise ValueError('incompatible anchor history')
        keep = (active & history.valid & (history.particle == particle) & (history.segment == segment)
                & (history.interval == interval).all(axis=-1) & (history.compliance == compliance))
        ratio = step / old_step
        initial[keep] = history.multiplier[keep] * (ratio * ratio)

    point, line = (prediction.predicted_position.copy() for prediction in predictions)
    multiplier = initial.copy()
    rows = [np.flatnonzero(mask) for mask in active.T]

    def apply(row, env, change):
        node = particle[row]
        point[env, node] += pbd.inv_mass[env, node, None] * change
        line[env[:, None], ends[env, row]] -= mobility[env, row, :, None] * change[:, None]

    if history is not None:
        for row, env in enumerate(rows):
            apply(row, env, initial[env, row])
    for _ in range(iterations):
        for row, env in enumerate(rows):
            pair = line[env[:, None], ends[env, row]]
            gap = point[env, particle[row]] - (weights[env, row, :, None] * pair).sum(axis=1)
            soft = alpha[env, row, None]
            change = -(gap + soft * multiplier[env, row]) / (response[env, row, None] + soft)
            multiplier[env, row] += change
            apply(row, env, change)

    point_load = np.zeros_like(point)
    line_load = np.zeros_like(line)
    for row, env in enumerate(rows):
        point_load[env, particle[row]] += multiplier[env, row]
        line_load[env[:, None], ends[env, row]] -= weights[env, row, :, None] * multiplier[env, row, None]

    def finish(nodes, prediction, position, load):
        fixed = prediction.fixed
        position[fixed] = nodes.position[fixed]
        velocity = pbd_velocity_recovery(step, nodes.position, position, nodes.inv_mass, nodes.valid)
        reaction = np.zeros_like(position)
        reaction[fixed] = -nodes.force[fixed] - load[fixed] / (step * step)
        return Side(prediction.predicted_position, position, velocity, reaction)

    snapshot = History(step[()], particle.copy(), segment.copy(), interval, compliance.copy(), active, multiplier)
    return AnchorStep(finish(pbd, predictions[0], point, point_load), finish(cable, predictions[1], line, line_load),
                      segment, weights, effective, initial, snapshot)
