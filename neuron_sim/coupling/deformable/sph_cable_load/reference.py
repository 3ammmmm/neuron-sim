"""Distributed SPH boundary forces on moving cable centerlines."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.sph_cable_load.static import BINDING as BINDING
from neuron_sim.coupling.deformable.sph_cable_load.static import Samples
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core import cable_nodal_force
from neuron_sim.sph.boundary.sph_boundary.reference import sph_boundary


class CableLoad(NamedTuple):
    active: np.ndarray
    sample_pos: np.ndarray
    sample_vel: np.ndarray
    tangent: np.ndarray
    length_weight: np.ndarray
    boundary_mass: np.ndarray
    density_increment: np.ndarray
    density: np.ndarray
    pressure: np.ndarray
    pressure_force: np.ndarray
    viscosity_force: np.ndarray
    particle_force: np.ndarray
    sample_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


def run(samples: Samples, pos, vel, mass, fluid_density, valid, position, velocity, inv_mass,
        node_valid=True, edge_valid=True, sample_valid=True, fixed=False, *, smoothing_length,
        reference_density, pressure_coefficient, viscosity) -> CableLoad:
    """Evaluate forces, without integration, in float32 or float64 as given by pos.

    Particle, node, edge and sample axes are (E,N), (E,M), (E,S), (E,S,Q);
    vectors append 3. Masks broadcast. fluid_density excludes this cable.
    Each active sample displaces pi*r²*ds at scalar reference_density. Disabled
    intervals are not redistributed. One SPH boundary wall per sample gives the load
    on the cable. node_force includes constrained nodes; reaction is the
    support force opposing it at fixed or zero-inverse-mass nodes.
    """
    pos = np.asarray(pos)
    dtype = pos.dtype
    if pos.ndim != 3 or pos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 pos (E,N,3)')
    nenv, nparticle = pos.shape[:2]
    position, velocity = (np.asarray(field, dtype=dtype) for field in (position, velocity))
    if position.ndim != 3 or position.shape[::2] != (nenv, 3) or velocity.shape != position.shape:
        raise ValueError('expected position and velocity (E,M,3)')
    if np.any(samples.edges >= position.shape[1]):
        raise ValueError('node index out of range')
    rho0 = np.asarray(reference_density, dtype=dtype)
    if rho0.ndim or not np.isfinite(rho0) or rho0 <= 0:
        raise ValueError('expected positive finite scalar reference_density')

    def mask(value, shape):
        result = np.broadcast_to(value, shape)
        if result.dtype != np.bool_:
            raise ValueError('expected boolean mask')
        return result

    valid = mask(valid, pos.shape[:2])
    nodes = mask(node_valid, position.shape[:2])
    inv_mass = np.broadcast_to(np.asarray(inv_mass, dtype=dtype), nodes.shape)
    constrained = nodes & (mask(fixed, nodes.shape) | (inv_mass == 0))
    start, end = samples.edges.T
    shape = (nenv, *samples.weight.shape)
    enabled = mask(edge_valid, shape[:2]) & nodes[:, start] & nodes[:, end]
    sample_valid = mask(sample_valid, shape)
    enabled &= sample_valid.any(axis=2)
    delta = np.subtract(position[:, end], position[:, start], out=np.zeros((*shape[:2], 3), dtype=dtype),
                        where=enabled[..., None])
    length = _math.norm(delta)
    active = sample_valid & (length > 0)[..., None]
    fraction = samples.fraction.astype(dtype, copy=False)[..., None]

    def interpolate(field):
        left = np.where(active[..., None], field[:, start, None], 0)
        right = np.where(active[..., None], field[:, end, None], 0)
        return left + fraction * (right - left)

    sample_pos = interpolate(position)
    sample_vel = interpolate(velocity)
    tangent = np.divide(delta[:, :, None], length[..., None, None], out=np.zeros_like(sample_pos),
                        where=active[..., None])
    length_weight = np.where(active, length[..., None] * samples.weight.astype(dtype, copy=False), 0)
    radius = samples.radius.astype(dtype, copy=False)
    boundary_mass = rho0 * dtype.type(np.pi) * radius**2 * length_weight

    count = samples.weight.size
    center = sample_pos.reshape(nenv, count, 3)
    wall_id = np.broadcast_to(np.arange(count), (nenv, count))
    pairs = np.indices((nparticle, count)).reshape(2, -1).T
    pairs = np.broadcast_to(pairs, (nenv, len(pairs), 2))
    boundary_valid = active.reshape(nenv, count)
    pair_valid = valid[:, :, None] & boundary_valid[:, None, :]
    increment, density, pressure, normal, viscous, load, _ = sph_boundary(
        pos, vel, mass, fluid_density, valid, center, boundary_mass.reshape(nenv, count),
        boundary_valid, wall_id, center, sample_vel.reshape(center.shape), np.zeros_like(center),
        pairs, pair_valid.reshape(pairs.shape[:2]), smoothing_length, rho0, pressure_coefficient, viscosity,
    )
    sample_force = load.reshape(sample_pos.shape)
    node_force = cable_nodal_force.run(
        samples.edges, ((1 - fraction) * sample_force).sum(axis=2), (fraction * sample_force).sum(axis=2),
        active.any(axis=2), position.shape[1],
    ).node_force
    reaction = np.where(constrained[..., None], -node_force, 0)
    return CableLoad(active, sample_pos, sample_vel, tangent, length_weight, boundary_mass,
                     increment, density, pressure, normal, viscous, normal + viscous,
                     sample_force, node_force, reaction)
