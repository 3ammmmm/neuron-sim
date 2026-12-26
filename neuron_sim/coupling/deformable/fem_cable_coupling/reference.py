"""Tension-only links from tetrahedral material points to cable nodes."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_node_step import reference as cable_node_step
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step


class FemCableCoupling(NamedTuple):
    anchor_position: np.ndarray
    anchor_velocity: np.ndarray
    tension: np.ndarray
    fem_force: np.ndarray
    cable_force: np.ndarray
    fem_reaction: np.ndarray
    cable_reaction: np.ndarray
    fem_position: np.ndarray
    fem_velocity: np.ndarray
    cable_position: np.ndarray
    cable_velocity: np.ndarray


def _nonnegative(value, shape, dtype):
    array = np.broadcast_to(np.asarray(value, dtype=dtype), shape)
    if not np.all(np.isfinite(array) & (array >= 0)):
        raise ValueError('expected finite nonnegative parameters')
    return array


def _support(position, inv_mass, fixed):
    mass_inv = _nonnegative(inv_mass, position.shape[:2], position.dtype)
    mask = np.broadcast_to(fixed, mass_inv.shape)
    if mask.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')
    return mass_inv, mask | (mass_inv == 0)


def run(tets, owner, weights, cable_node, rest_length, stiffness, damping,
        fem_position, fem_velocity, fem_inv_mass, fem_fixed,
        cable_position, cable_velocity, cable_inv_mass, cable_fixed, dt) -> FemCableCoupling:
    """Evaluate all links at the input frame, then advance both sides once.

    Static owner and cable_node index one tet and one endpoint per link.
    Weights (link, 4) follow local tet order. Link parameters broadcast to
    (env, link), states are (env, node, 3), dt is scalar or (env, 1).
    Slack (length <= rest) carries no damping. Loads exclude reactions;
    fixed and zero-inverse-mass nodes retain their input position and velocity.
    """
    dtype = fem_position.dtype
    if dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 states')
    for position, velocity in ((fem_position, fem_velocity), (cable_position, cable_velocity)):
        if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
            raise ValueError('expected matching (env, node, 3) states')
        if position.dtype != dtype or velocity.dtype != dtype or len(position) != len(fem_position):
            raise ValueError('expected matching environments and precision')

    tets, owner, cable_node = map(np.asarray, (tets, owner, cable_node))
    if tets.ndim != 2 or tets.shape[1] != 4 or owner.ndim != 1 or owner.shape != cable_node.shape:
        raise ValueError('expected (tet, 4) topology and two (link,) index arrays')
    for indices, size in ((tets, fem_position.shape[1]), (owner, len(tets)), (cable_node, cable_position.shape[1])):
        if indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= size):
            raise ValueError('invalid coupling indices')
    weights = np.asarray(weights, dtype=dtype)
    if weights.shape != (len(owner), 4) or not np.all(weights >= 0) or not np.all(
        np.abs(weights.sum(axis=1) - 1) <= 8 * np.finfo(dtype).eps
    ):
        raise ValueError('expected nonnegative barycentric weights summing to one')

    shape = (len(fem_position), len(owner))
    rest = _nonnegative(rest_length, shape, dtype)
    spring = _nonnegative(stiffness, shape, dtype)
    damper = _nonnegative(damping, shape, dtype)
    step = _nonnegative(dt, (shape[0], 1), dtype)
    fem_inv_mass, fem_fixed = _support(fem_position, fem_inv_mass, fem_fixed)
    cable_inv_mass, cable_fixed = _support(cable_position, cable_inv_mass, cable_fixed)

    nodes = tets[owner]
    anchor = np.sum(weights[..., None] * fem_position[:, nodes], axis=2)
    speed = np.sum(weights[..., None] * fem_velocity[:, nodes], axis=2)
    length, direction = _normalize(cable_position[:, cable_node] - anchor)
    rate = np.sum((cable_velocity[:, cable_node] - speed) * direction, axis=-1)
    trial = spring * (length - rest) + damper * rate
    tension = np.where(length > rest, np.maximum(trial, 0), 0)
    pull = tension[..., None] * direction

    local_force = weights[..., None] * pull[:, :, None, :]
    fem = fem_nodal_step(nodes, local_force, True, np.zeros_like(fem_position), fem_inv_mass,
                         fem_fixed, fem_position, fem_velocity, step)
    cable_force = np.zeros_like(cable_position)
    np.add.at(cable_force, (np.arange(shape[0])[:, None], cable_node), -pull)
    cable = cable_node_step.run(cable_position, cable_velocity, cable_force, cable_inv_mass, 0, step, True, cable_fixed)
    return FemCableCoupling(
        anchor, speed, tension, fem.total_force, cable_force,
        np.where(fem_fixed[..., None], -fem.total_force, 0), np.where(cable_fixed[..., None], -cable_force, 0),
        fem.position, fem.velocity, cable.position, cable.velocity,
    )
