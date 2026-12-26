"""Zero-rest vector springs and dashpots on a material cable and a FEM surface."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.deformable.cable_fem_attachment.static import BINDING as BINDING


class CableFemAttachment(NamedTuple):
    valid: np.ndarray
    segment: np.ndarray
    cable_weights: np.ndarray
    cable_anchor: np.ndarray
    fem_anchor: np.ndarray
    cable_anchor_velocity: np.ndarray
    fem_anchor_velocity: np.ndarray
    relative_position: np.ndarray
    relative_velocity: np.ndarray
    link_force: np.ndarray
    cable_moment: np.ndarray
    fem_moment: np.ndarray
    cable_force: np.ndarray
    fem_force: np.ndarray
    cable_reaction: np.ndarray
    fem_reaction: np.ndarray
    cable_velocity: np.ndarray
    fem_velocity: np.ndarray


def _locate(length, arc):
    segment = np.full(arc.shape, -1, np.int32)
    basis = np.zeros((*arc.shape, 2), arc.dtype)
    for env, row in enumerate(length):
        knots = np.concatenate((np.zeros(1, row.dtype), np.cumsum(row)))
        edges = np.flatnonzero(np.diff(knots) > 0)
        if not edges.size:
            continue
        inside = (arc[env] >= 0) & (arc[env] <= knots[-1])
        coordinate = arc[env, inside]
        index = edges[np.searchsorted(knots[edges], coordinate, side='right') - 1]
        fraction = (coordinate - knots[index]) / (knots[index + 1] - knots[index])
        segment[env, inside] = index
        basis[env, inside, 0] = 1 - fraction
        basis[env, inside, 1] = fraction
    return segment, basis


def run(cable_position, cable_velocity, cable_inv_mass, cable_fixed,
        fem_position, fem_velocity, fem_inv_mass, fem_fixed,
        rest_length, arc_length, faces, weights, stiffness, damping, dt, active=True) -> CableFemAttachment:
    """Sample both input frames, sum all links, then update velocities only.

    States are (env, node, 3); consecutive cable nodes have material lengths
    (env, node-1). Arc, coefficients and active broadcast to (env, link),
    triangle indices and material weights to (env, link, 3). Internal knots
    choose the next positive span, the closed end the last positive span.
    Current cable collapse does not change addressing. Disabled, out-of-range,
    all-zero-span, bad face/weight, collinear and bad coefficient links give
    segment -1 and zero link data. Fixed or zero-inverse-mass nodes retain
    their prescribed velocity and react against the total applied load.

    Relative fields are FEM minus cable. Link force acts on the cable; the
    two moments are per link about the world origin, excluding reactions.
    Their sum is -relative_position cross (damping * relative_velocity).
    """
    dtype = cable_position.dtype
    nenv = len(cable_position)
    for position, velocity in ((cable_position, cable_velocity), (fem_position, fem_velocity)):
        if position.ndim != 3 or position.shape != (nenv, position.shape[1], 3) or velocity.shape != position.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype or velocity.dtype != dtype:
            raise TypeError('states must share float32 or float64 precision')

    def real(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    def nonnegative(value, shape):
        array = real(value, shape)
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError('expected finite nonnegative lengths, inverse masses and timestep')
        return array

    def mask(value, shape):
        array = np.broadcast_to(value, shape)
        if array.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        return array

    faces = np.asarray(faces)
    if faces.ndim not in (2, 3) or faces.shape[-1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer triangle indices')
    shape = (nenv, faces.shape[-2])
    faces = np.broadcast_to(faces, (*shape, 3))
    bary = real(weights, faces.shape)
    spring, drag = real(stiffness, shape), real(damping, shape)
    step = nonnegative(dt, (nenv, 1))
    length = nonnegative(rest_length, (nenv, max(cable_position.shape[1] - 1, 0)))
    segment, basis = _locate(length, real(arc_length, shape))
    valid = mask(active, shape) & (segment >= 0)
    valid &= ((faces >= 0) & (faces < fem_position.shape[1])).all(-1)
    valid &= ((bary >= 0) & (bary <= 1)).all(-1)
    valid &= abs(bary.sum(-1) - 1) <= 3 * np.finfo(dtype).eps
    for coefficient in (spring, drag):
        valid &= np.isfinite(coefficient) & (coefficient >= 0)
    env, link = np.nonzero(valid)
    triangle = fem_position[env[:, None], faces[valid]]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    valid[env, link] = (normal != 0).any(-1) & np.isfinite(normal).all(-1)
    segment[~valid] = -1
    basis[~valid] = 0
    env = np.nonzero(valid)[0][:, None]
    edges = segment[valid, None] + np.arange(2)
    triangles = faces[valid]

    def sample(field, nodes, interpolation):
        result = np.zeros((*shape, 3), dtype)
        result[valid] = (field[env, nodes] * interpolation[valid, :, None]).sum(axis=1)
        return result

    cable = sample(cable_position, edges, basis)
    fem = sample(fem_position, triangles, bary)
    cable_speed = sample(cable_velocity, edges, basis)
    fem_speed = sample(fem_velocity, triangles, bary)
    gap, slip = fem - cable, fem_speed - cable_speed
    load = np.zeros_like(gap)
    load[valid] = spring[valid, None] * gap[valid] + drag[valid, None] * slip[valid]

    def commit(velocity, inv_mass, fixed, nodes, interpolation, force):
        inverse = nonnegative(inv_mass, velocity.shape[:2])
        held = mask(fixed, inverse.shape) | (inverse == 0)
        total = np.zeros_like(velocity)
        np.add.at(total, (env, nodes), interpolation[valid, :, None] * force[valid, None, :])
        reaction = np.where(held[..., None], -total, 0)
        change = (step * inverse)[..., None] * total
        updated = np.where(held[..., None] | (change == 0), velocity, velocity + change)
        return total, reaction, updated

    cable_force, cable_reaction, cable_next = commit(cable_velocity, cable_inv_mass, cable_fixed, edges, basis, load)
    fem_force, fem_reaction, fem_next = commit(fem_velocity, fem_inv_mass, fem_fixed, triangles, bary, -load)
    return CableFemAttachment(valid, segment, basis, cable, fem, cable_speed, fem_speed, gap, slip, load,
                              np.cross(cable, load), np.cross(fem, -load), cable_force, fem_force,
                              cable_reaction, fem_reaction, cable_next, fem_next)
