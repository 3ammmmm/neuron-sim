"""Two-way, velocity-only SPH drag on dynamic cable segments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core import cable_nodal_force


class CableExchange(NamedTuple):
    sample_pos: np.ndarray
    tangent: np.ndarray
    sample_vel: np.ndarray
    fluid_vel: np.ndarray
    axial_force: np.ndarray
    transverse_force: np.ndarray
    particle_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    vel: np.ndarray
    velocity: np.ndarray


def sph_cable_exchange(pos, vel, mass, density, valid, position, velocity, inv_mass, edges,
                       smoothing_length, axial_drag, transverse_drag, dt, *, fraction=0.5,
                       edge_valid=True, node_valid=True, fixed=False) -> CableExchange:
    """Sample once per edge at fraction in [0,1] and integrate the exchange impulse.

    Particle and node vectors are (E,N,3) and (E,M,3); scalar fields broadcast
    over their first two axes. Static edges (S,2) index nodes. Drag coefficients
    (N s/m²), fraction and edge_valid broadcast to (E,S). h is scalar, dt scalar
    or (E,). The first six outputs are (E,S,3); fluid_vel is the local average.
    Empty support gives zero fluid_vel and loads. Fixed or zero-inverse-mass
    nodes retain prescribed velocity and report the opposing support force.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    vel, position, velocity = (np.asarray(value, dtype=dtype) for value in (vel, position, velocity))
    if position.ndim != 3 or position.shape[::2] != (len(pos), 3):
        raise ValueError('expected position (E,M,3)')
    if vel.shape != pos.shape or velocity.shape != position.shape:
        raise ValueError('velocity must match position on each side')
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (S,2)')
    if np.any(edges < 0) or np.any(edges >= position.shape[1]):
        raise ValueError('node index out of range')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    edge_shape = (len(pos), len(edges))
    fraction, axial_drag, transverse_drag = (
        field(value, edge_shape) for value in (fraction, axial_drag, transverse_drag)
    )
    step = field(dt, (len(pos),))[:, None]
    radius = np.asarray(smoothing_length, dtype=dtype)
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite scalar smoothing_length')
    if any(np.any(~np.isfinite(value) | (value < 0)) for value in (fraction, axial_drag, transverse_drag, step)):
        raise ValueError('expected finite nonnegative fraction, drag and dt')
    if np.any(fraction > 1):
        raise ValueError('fraction must not exceed one')

    mass, density = (field(value, pos.shape[:2]) for value in (mass, density))
    particles = mask(valid, mass.shape) & np.isfinite(mass) & (mass > 0) & np.isfinite(density) & (density > 0)
    particles &= np.isfinite(pos).all(-1) & np.isfinite(vel).all(-1)
    volume = np.divide(mass, density, out=np.zeros_like(mass), where=particles)
    inv_mass = field(inv_mass, position.shape[:2])
    nodes = mask(node_valid, inv_mass.shape) & np.isfinite(inv_mass) & (inv_mass >= 0)
    nodes &= np.isfinite(position).all(-1) & np.isfinite(velocity).all(-1)
    constrained = nodes & (mask(fixed, nodes.shape) | (inv_mass == 0))
    start, end = edges.T
    enabled = mask(edge_valid, edge_shape) & nodes[:, start] & nodes[:, end]

    def endpoints(values):
        left = np.where(enabled[..., None], values[:, start], 0)
        right = np.where(enabled[..., None], values[:, end], 0)
        return left, right - left

    origin, delta = endpoints(position)
    initial, change = endpoints(velocity)
    length = _math.norm(delta)
    active = enabled & (length > 0)
    tangent = np.divide(delta, length[..., None], out=np.zeros_like(delta), where=active[..., None])
    sample_pos = origin + fraction[..., None] * delta
    sample_vel = initial + fraction[..., None] * change
    fluid_vel = np.zeros_like(delta)
    axial_force = np.zeros_like(delta)
    transverse_force = np.zeros_like(delta)
    particle_force = np.zeros_like(pos)
    for edge in range(len(edges)):
        usable = particles & active[:, edge, None]
        offset = np.subtract(pos, sample_pos[:, edge, None], out=np.zeros_like(pos), where=usable[..., None])
        kernel = np.maximum(1 - np.sum((offset / radius)**2, axis=-1), 0) ** 3
        weight = np.where(usable, volume * kernel, 0)
        total = weight.sum(axis=1, keepdims=True)
        np.divide(weight, total, out=weight, where=total > 0)
        slip = np.subtract(vel, sample_vel[:, edge, None], out=np.zeros_like(vel), where=weight[..., None] > 0)
        relative = np.sum(weight[..., None] * slip, axis=1)
        fluid_vel[:, edge] = np.where(total > 0, sample_vel[:, edge] + relative, 0)
        direction = tangent[:, edge]
        parallel = np.sum(relative * direction, axis=-1, keepdims=True) * direction
        axial_force[:, edge] = (length[:, edge] * axial_drag[:, edge])[:, None] * parallel
        transverse_force[:, edge] = (length[:, edge] * transverse_drag[:, edge])[:, None] * (relative - parallel)
        load = axial_force[:, edge] + transverse_force[:, edge]
        particle_force -= weight[..., None] * load[:, None]

    force = axial_force + transverse_force
    node_force = cable_nodal_force.run(edges, (1 - fraction[..., None]) * force, fraction[..., None] * force,
                                      active, position.shape[1]).node_force
    reaction = np.where(constrained[..., None], -node_force, 0)
    next_vel = vel.copy()
    moving = particles & (step != 0) & np.any(particle_force != 0, axis=-1)
    scale = np.divide(step, mass, out=np.zeros_like(mass), where=moving)
    next_vel[moving] += scale[moving, None] * particle_force[moving]
    next_velocity = velocity.copy()
    free = nodes & ~constrained & (step != 0) & np.any(node_force != 0, axis=-1)
    next_velocity[free] += (step * np.where(free, inv_mass, 0))[free, None] * node_force[free]
    return CableExchange(sample_pos, tangent, sample_vel, fluid_vel, axial_force, transverse_force,
                         particle_force, node_force, reaction, next_vel, next_velocity)
