"""Batched angular momentum accounting for affine particle-to-grid transfer."""

from typing import NamedTuple

import numpy as np


class ParticleTerms(NamedTuple):
    first_moment: np.ndarray
    affine_moment: np.ndarray
    momentum: np.ndarray
    orbital: np.ndarray
    spin: np.ndarray
    offset: np.ndarray
    angular: np.ndarray


class Balance(NamedTuple):
    momentum: np.ndarray
    orbital: np.ndarray
    spin: np.ndarray
    offset: np.ndarray
    angular: np.ndarray
    momentum_before: np.ndarray
    momentum_after: np.ndarray
    grid_before: np.ndarray
    grid_after: np.ndarray
    transfer_error: np.ndarray
    exchange: np.ndarray
    residual: np.ndarray


class Ledger(NamedTuple):
    particle: ParticleTerms
    by_material: Balance
    total: Balance


def mpm_angular_ledger(position, mass, velocity, affine, valid, material, node_index, weight, neighbor_valid,
                       node_position, grid_before, grid_after, reference, external_impulse, reference_after=None):
    """Resolve particle terms and compare two independent grid momentum snapshots.

    Particle fields use (env, particle), with xyz, (3, 3) velocity gradient
    or neighbor slot suffixes. Positive weights on enabled positive-mass
    particles are used as supplied, without normalization. Node positions
    are physical (node, 3) or (env, node, 3). Grid momenta are (env, node,
    material, 3), or (env, node, 3) for one material (id 0).

    For r = particle - reference, d = node - particle and a = mass * weight,
    first_moment = sum(a d), affine_moment = sum(a (C d) d^T). Orbital uses
    sum(a) r x v, spin sums a d x (C d), and offset includes both linear
    terms in d. Momentum includes the affine drift C first_moment.

    References broadcast to (env, 3). Particle and before terms use reference;
    after uses reference_after (default reference). Transfer error is before
    minus particle. Exchange is after minus before, both about reference_after.
    Residual subtracts the known external angular impulse about that same point,
    (env, material, 3) or (env, 3) for one material. Balance vectors are
    (env, material, 3) and (env, 3) for by_material and total respectively.
    """
    dtype = mass.dtype
    fields = (position, velocity, affine, weight, node_position, grid_before, grid_after)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise TypeError('particle and grid fields must share float32 or float64 precision')
    if mass.ndim != 2 or valid.shape != mass.shape or material.shape != mass.shape:
        raise ValueError('expected particle scalars on (env, particle)')
    if position.shape != (*mass.shape, 3) or velocity.shape != position.shape or affine.shape != (*position.shape, 3):
        raise ValueError('inconsistent particle vectors or gradient')
    if weight.ndim != 3 or weight.shape[:2] != mass.shape:
        raise ValueError('expected weights on (env, particle, slot)')
    if node_index.shape != weight.shape or neighbor_valid.shape != weight.shape:
        raise ValueError('inconsistent neighbor slots')
    if valid.dtype != bool or neighbor_valid.dtype != bool:
        raise TypeError('expected boolean masks')
    if material.dtype.kind not in 'iu' or node_index.dtype.kind not in 'iu':
        raise TypeError('expected integer indices')
    nenv = len(mass)
    if grid_before.shape != grid_after.shape or grid_before.ndim not in (3, 4):
        raise ValueError('inconsistent grid momentum snapshots')
    if grid_before.shape[0] != nenv or grid_before.shape[-1] != 3:
        raise ValueError('expected batched grid vectors')
    if grid_before.ndim == 3:
        grid_before = grid_before[:, :, None, :]
        grid_after = grid_after[:, :, None, :]
    _, nnode, nmaterial, _ = grid_before.shape
    if node_position.shape not in ((nnode, 3), (nenv, nnode, 3)):
        raise ValueError('expected physical positions for all nodes')
    nodes = np.broadcast_to(node_position, (nenv, nnode, 3))
    start = np.broadcast_to(np.asarray(reference, dtype=dtype), (nenv, 3))
    end = start if reference_after is None else np.broadcast_to(np.asarray(reference_after, dtype=dtype), start.shape)
    impulse = np.asarray(external_impulse, dtype=dtype)
    if nmaterial == 1 and impulse.shape == (nenv, 3):
        impulse = impulse[:, None, :]
    if impulse.shape != (nenv, nmaterial, 3):
        raise ValueError('expected angular impulse per environment and material')

    active = (valid & (mass > 0))[..., None] & neighbor_valid & (weight > 0)
    env, particle, slot = np.nonzero(active)
    node = node_index[env, particle, slot]
    if np.any(node < 0) or np.any(node >= nnode):
        raise IndexError('active node outside grid')
    source = np.nonzero(active.any(axis=-1))
    phase = material[source]
    if np.any(phase < 0) or np.any(phase >= nmaterial):
        raise IndexError('active material outside grid')

    index = env, particle
    delta = nodes[env, node] - position[index]
    amount = mass[index] * weight[env, particle, slot]
    weighted = amount[:, None] * delta
    supported_mass = np.zeros_like(mass)
    first = np.zeros_like(position)
    second = np.zeros_like(affine)
    np.add.at(supported_mass, index, amount)
    np.add.at(first, index, weighted)
    np.add.at(second, index, weighted[:, :, None] * delta[:, None, :])

    moment = np.zeros_like(affine)
    moment[source] = affine[source] @ second[source]
    spin = moment[..., [2, 0, 1], [1, 2, 0]] - moment[..., [1, 2, 0], [2, 0, 1]]
    arm = position[source] - start[source[0]]
    linear = supported_mass[source][:, None] * velocity[source]
    drift = np.einsum('nij,nj->ni', affine[source], first[source])
    momentum = np.zeros_like(position)
    orbital = np.zeros_like(position)
    offset = np.zeros_like(position)
    momentum[source] = linear + drift
    orbital[source] = np.cross(arm, linear)
    offset[source] = np.cross(first[source], velocity[source]) + np.cross(arm, drift)
    terms = ParticleTerms(first, moment, momentum, orbital, spin, offset, orbital + spin + offset)

    def group(vector):
        result = np.zeros((nenv, nmaterial, 3), dtype=dtype)
        np.add.at(result, (source[0], phase), vector[source])
        return result

    before = np.cross((nodes - start[:, None])[:, :, None], grid_before).sum(axis=1)
    final_arm = (nodes - end[:, None])[:, :, None]
    after = np.cross(final_arm, grid_after).sum(axis=1)
    exchange = np.cross(final_arm, grid_after - grid_before).sum(axis=1)
    angular = group(terms.angular)
    grouped = Balance(group(momentum), group(orbital), group(spin), group(offset), angular,
                      grid_before.sum(axis=1), grid_after.sum(axis=1), before, after, before - angular,
                      exchange, exchange - impulse)
    return Ledger(terms, grouped, Balance(*(field.sum(axis=1) for field in grouped)))
