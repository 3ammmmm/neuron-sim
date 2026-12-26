"""Transverse shear of directed cable segments with independent material frames."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.cable.core import cable_nodal_force


class CableShear(NamedTuple):
    strain: np.ndarray
    rate: np.ndarray
    elastic_force: np.ndarray
    damping_force: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    torque_start: np.ndarray
    torque_end: np.ndarray
    node_force: np.ndarray
    node_torque: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    edge_valid: np.ndarray


def run(position, edges, velocity, quat, omega, rest_length, stiffness, damping, edge_valid=True) -> CableShear:
    """Evaluate shear without advancing positions or frames.

    Position, velocity and world omega are (nenv, nnode, 3). Each directed
    edge has a material-to-world wxyz quaternion; local z is longitudinal.
    The section spins at the mean endpoint omega, so its work-conjugate
    moment splits equally. Elastic and damping forces act on the start.
    Length and mask broadcast to (nenv, nedge), moduli to (nenv, nedge, 2).
    Energy (J) and positive dissipated power (W) are per reference segment.
    """
    dtype = position.dtype
    nenv, nnode, _ = position.shape
    shape = (nenv, len(edges))
    start, end = edges.T
    velocity = np.asarray(velocity, dtype=dtype)
    omega = np.asarray(omega, dtype=dtype)
    quat = np.broadcast_to(np.asarray(quat, dtype=dtype), (*shape, 4))
    length = np.broadcast_to(np.asarray(rest_length, dtype=dtype), shape)
    delta = position[:, end] - position[:, start]
    norm = np.linalg.norm(quat, axis=-1)
    valid = np.broadcast_to(edge_valid, shape) & (length > 0) & (norm > 0) & np.any(delta != 0, axis=-1)
    valid &= np.isfinite(length) & np.isfinite(norm)
    length = np.where(valid, length, 0)
    unit = np.divide(quat, norm[..., None], out=np.zeros_like(quat), where=valid[..., None])
    axes = _math.quat_to_mat(unit)[..., :2]
    spin = (omega[:, start] + omega[:, end]) * 0.5
    relative = velocity[:, end] - velocity[:, start] - np.cross(spin, delta)

    def transverse(vector):
        local = np.sum(axes * vector[..., None], axis=-2)
        return np.divide(local, length[..., None], out=np.zeros_like(local), where=valid[..., None])

    strain = transverse(delta)
    rate = transverse(relative)
    elastic = np.asarray(stiffness, dtype=dtype) * strain
    viscous = np.asarray(damping, dtype=dtype) * rate
    elastic_force = np.sum(axes * elastic[..., None, :], axis=-1)
    damping_force = np.sum(axes * viscous[..., None, :], axis=-1)
    force = elastic_force + damping_force
    torque = 0.5 * np.cross(delta, force)
    node_force = cable_nodal_force.run(edges, force, -force, valid, nnode).node_force
    node_torque = cable_nodal_force.run(edges, torque, torque, valid, nnode).node_force
    energy = 0.5 * length * np.sum(elastic * strain, axis=-1)
    dissipation = length * np.sum(viscous * rate, axis=-1)
    return CableShear(strain, rate, elastic_force, damping_force, force, -force, torque, torque.copy(),
                      node_force, node_torque, energy, dissipation, valid)
