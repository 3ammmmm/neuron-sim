"""Unilateral, finite-stroke buffers for sliding masses on a polyline."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.supports.cable_slider_stop.static import BINDING as BINDING
from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.cable.supports.cable_sliding_mass.reference import _locate


class CableSliderStop(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    arc_length: np.ndarray
    slider_velocity: np.ndarray
    compression: np.ndarray
    closing_speed: np.ndarray
    force: np.ndarray
    slider_force: np.ndarray
    node_force: np.ndarray
    support_reaction: np.ndarray
    dissipation: np.ndarray
    history: np.ndarray
    released: np.ndarray


def _prefix(length):
    return np.pad(np.cumsum(length, axis=1), ((0, 0), (1, 0)))


def _compression(total, arc, travel):
    distance = np.stack((arc, total - arc), axis=-1)
    return np.where(total[..., None] > 0, np.maximum(travel - distance, 0), 0)


def run(position, velocity, arc_length, slider_velocity, mass, inv_mass, travel, stiffness, damping,
        dt, history=0, fixed=False) -> CableSliderStop:
    """Step one (nenv, nnode, 3) chain per row, sampling both stops at entry.

    arc_length (nenv, nslider) is current distance from the first node. mass
    broadcasts to it; slider_velocity adds a world xyz axis. Stop parameters
    and history add a left/right axis instead. dt is scalar or per environment.
    inv_mass and fixed broadcast to nodes; constrained nodes have zero transport.

    Stops act along the first/last nonempty edge, not the end-to-end chord.
    force is repulsive magnitude per pair. node_force includes each reaction
    once, before constraints. dissipation is this step's clipped damper work;
    history accumulates it only through uninterrupted compression. The arc
    follows the entry segment's motion plus tangential slip, bounded by the
    new length. No hard-stop or corner-turning impulse is applied here.
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[1] < 2 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (nenv, nnode, 3) states with at least two nodes')
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise ValueError('expected matching float32 or float64 states')

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
        if not np.all(np.isfinite(array)):
            raise ValueError('expected finite inputs')
        return array

    shape = np.shape(arc_length)
    if len(shape) != 2 or shape[0] != len(position):
        raise ValueError('expected arc_length of shape (nenv, nslider)')
    if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
        raise ValueError('expected finite node states')
    arc = parameter(arc_length, shape)
    slider_velocity = parameter(slider_velocity, (*shape, 3))
    mass = parameter(mass, shape)
    inv_mass = parameter(inv_mass, position.shape[:2])
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    dt = parameter(dt, (len(position),))[:, None]
    travel, stiffness, damping, history = (
        parameter(value, (*shape, 2)) for value in (travel, stiffness, damping, history)
    )
    if np.any(mass <= 0) or any(np.any(value < 0) for value in (inv_mass, travel, stiffness, damping, dt, history)):
        raise ValueError('expected positive masses and nonnegative parameters')

    length, tangent = _normalize(np.diff(position, axis=1))
    prefix = _prefix(length)
    total = prefix[:, -1:]
    arc = np.clip(arc, 0, total)
    env = np.arange(len(position))[:, None]
    ends = np.concatenate((np.zeros_like(total), total), axis=1)
    edge, _ = _locate(prefix, length, ends)
    inward = tangent[env, edge]
    inward[:, 1] *= -1
    constrained = fixed | (inv_mass == 0)
    transport = np.where(constrained[..., None], 0, velocity)
    relative = transport[:, None, [0, -1]] - slider_velocity[:, :, None]
    closing = np.sum(relative * inward[:, None], axis=-1)
    compression = _compression(total, arc, travel)
    active = compression > 0
    spring = stiffness * compression
    damper = np.where(active, np.maximum(damping * closing, -spring), 0)
    force = spring + damper
    dissipation = dt[..., None] * damper * closing

    pair = force[..., None] * inward[:, None]
    slider_force = pair.sum(axis=2)
    node_force = np.zeros_like(position)
    node_force[:, [0, -1]] = -pair.sum(axis=1)
    reaction = np.where(constrained[..., None], -node_force, 0)
    nodes = cable_node_step.run(position, velocity, node_force, inv_mass, 0, dt, True, constrained)
    speed = slider_velocity + dt[..., None] * slider_force / mass[..., None]

    segment, fraction = _locate(prefix, length, arc)
    next_length, _ = _normalize(np.diff(nodes.position, axis=1))
    next_prefix = _prefix(next_length)
    next_total = next_prefix[:, -1:]
    motion = np.where(constrained[..., None], 0, nodes.velocity)
    start = motion[env, segment]
    local = start + fraction[..., None] * (motion[env, segment + 1] - start)
    slip = np.sum((speed - local) * tangent[env, segment], axis=-1)
    stretch = next_prefix - prefix
    shift = stretch[env, segment] + fraction * (next_length - length)[env, segment]
    next_arc = np.where(segment >= 0, np.clip(arc + shift + dt * slip, 0, next_total), 0)
    retained = _compression(next_total, next_arc, travel) > 0
    history = np.where(active & retained, history + dissipation, 0)
    return CableSliderStop(nodes.position, nodes.velocity, next_arc, speed, compression, closing, force,
                           slider_force, node_force, reaction, dissipation, history, active & ~retained)
