"""Velocity projection at shared rigid, triangle and segment anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class JointResult(NamedTuple):
    point_velocity: np.ndarray
    response: np.ndarray
    rank_deficient: np.ndarray
    impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray
    cloth_impulse: np.ndarray
    cable_impulse: np.ndarray
    body_reaction: np.ndarray
    angular_reaction: np.ndarray
    cloth_reaction: np.ndarray
    cable_reaction: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    cloth_velocity: np.ndarray
    cable_velocity: np.ndarray


def _matvec(matrix, vector):
    return (matrix @ vector[..., None])[..., 0]


def _blocks(arm, mass, inertia, diagonal):
    """Complete null modes before factorization; project their RHS to zero.

    For a mobile body alone only the common mode responds, with block
    2 * rigid. With a fixed body each zero diagonal nulls a three-vector.
    """
    eye = np.eye(3, dtype=arm.dtype)
    skew = np.cross(eye, arm[..., None, :])
    rigid = mass[..., None, None] * eye + skew @ inertia @ skew.swapaxes(-1, -2)
    response = np.tile(rigid, (2, 2))
    axes = np.arange(6)
    response[..., axes, axes] += diagonal.repeat(3, axis=-1)

    missing = (mass[..., None] == 0) & (diagonal == 0)
    paired = (mass > 0) & (diagonal == 0).all(axis=-1)
    system = response.copy()
    system[..., axes, axes] += missing.repeat(3, axis=-1)
    system[paired] = np.kron(2 * np.eye(2, dtype=arm.dtype), rigid[paired])
    lower, failed = _chol.factor(system.reshape(-1, 6, 6))
    if failed.any():
        raise ValueError('joint response is not numerically positive definite on its mobile modes')
    return response, lower.reshape(system.shape), missing, paired


def run(velocity, omega, xquat, inv_mass, inv_inertia, cloth_velocity, cloth_inv_mass,
        cable_velocity, cable_inv_mass, bindings, local_anchor, weights, coordinate,
        *, compliance=0, iterations=1) -> JointResult:
    """Sweep explicit joints in binding order, without integrating positions.

    World velocities have shape (env, count, 3); xquat is unit wxyz and
    local_anchor a body-frame COM offset. World inverse inertia broadcasts
    to (env, body, 3, 3) and must be SPD for mobile bodies. Inverse masses
    broadcast to (env, count); zero prescribes velocity (and spin) exactly.
    Each shared integer binding lists body, three face nodes, two edge nodes.
    Anchor and weights broadcast to (env, joint, 3), coordinate to (env, joint).

    Initial point speeds are ordered body, cloth, cable. Impulses on cloth
    and cable solve v_side - v_body + compliance * impulse = 0. Compliance
    is velocity per impulse, broadcast to (env, joint, 2); response includes
    this diagonal. Singular blocks project onto the reachable modes with
    minimum-norm increments. Reactions cancel applied impulses at fixed ends.
    Pass the last four outputs as the next velocity state; impulses start cold.
    """
    dtype = velocity.dtype
    nenv = len(velocity)
    states = velocity, omega, cloth_velocity, cable_velocity
    if dtype not in (np.float32, np.float64) or any(state.dtype != dtype for state in states):
        raise TypeError('expected matching float32 or float64 velocities')
    if any(state.ndim != 3 or state.shape[::2] != (nenv, 3) for state in states) or omega.shape != velocity.shape:
        raise ValueError('expected (env, count, 3) velocities and matching rigid spin')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 6 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (joint, 6) bindings')
    body, face, edge = bindings[:, 0], bindings[:, 1:4], bindings[:, 4:]
    for index, state in zip((body, face, edge), (velocity, cloth_velocity, cable_velocity), strict=True):
        if np.any(index < 0) or np.any(index >= state.shape[1]):
            raise IndexError('joint index out of bounds')
        if index.ndim == 2 and np.any(np.diff(np.sort(index, axis=1), axis=1) == 0):
            raise ValueError('expected distinct nodes within each element')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape)

    shape = (nenv, len(bindings))
    bary = field(weights, (*shape, 3))
    fraction = field(coordinate, shape)
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(-1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('invalid barycentric weights')
    if not np.all((fraction >= 0) & (fraction <= 1)):
        raise ValueError('expected segment coordinate in [0, 1]')
    segment = np.stack((1 - fraction, fraction), axis=-1)
    soft = field(compliance, (*shape, 2))
    mass = field(inv_mass, velocity.shape[:2])
    cloth = field(cloth_inv_mass, cloth_velocity.shape[:2])
    cable = field(cable_inv_mass, cable_velocity.shape[:2])
    for value in (mass, cloth, cable, soft):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative inverse mass and compliance')
    inertia = field(inv_inertia, (*mass.shape, 3, 3))
    inertia = np.where(mass[..., None, None] == 0, 0, inertia)
    quat = field(xquat, (*mass.shape, 4))
    arm = _math.rotate(field(local_anchor, (*shape, 3)), quat[:, body])
    diagonal = np.stack(((cloth[:, face] * bary**2).sum(-1), (cable[:, edge] * segment**2).sum(-1)), -1)
    response, lower, missing, paired = _blocks(arm, mass[:, body], inertia[:, body], diagonal + soft)

    linear, spin, fabric, wire = (state.copy() for state in states)
    totals = tuple(np.zeros_like(state) for state in states)
    impulses = np.zeros((*shape, 2, 3), dtype=dtype)

    def interpolate(values, basis):
        return (values * basis[..., None]).sum(axis=-2)

    initial = np.stack((linear[:, body] + np.cross(spin[:, body], arm),
                        interpolate(fabric[:, face], bary), interpolate(wire[:, edge], segment)), axis=2)
    for _ in range(iterations):
        for joint, owner in enumerate(body):
            rigid = linear[:, owner] + np.cross(spin[:, owner], arm[:, joint])
            rhs = np.stack((interpolate(rigid[:, None] - fabric[:, face[joint]], bary[:, joint]),
                            interpolate(rigid[:, None] - wire[:, edge[joint]], segment[:, joint])), axis=1)
            rhs -= soft[:, joint, :, None] * impulses[:, joint]
            rhs[missing[:, joint]] = 0
            shared = paired[:, joint]
            rhs[shared] = rhs[shared].mean(axis=1, keepdims=True)
            delta = _chol.solve(lower[:, joint], rhs.reshape(nenv, 6)).reshape(nenv, 2, 3)
            impulses[:, joint] += delta
            push = -delta.sum(axis=1)
            twist = np.cross(arm[:, joint], push)
            totals[0][:, owner] += push
            totals[1][:, owner] += twist
            linear[:, owner] += mass[:, owner, None] * push
            spin[:, owner] += _matvec(inertia[:, owner], twist)
            for side, nodes, basis, inverse, speed in (
                (0, face[joint], bary[:, joint], cloth, fabric),
                (1, edge[joint], segment[:, joint], cable, wire),
            ):
                load = basis[..., None] * delta[:, side, None]
                totals[side + 2][:, nodes] += load
                speed[:, nodes] += inverse[:, nodes, None] * load

    reactions = []
    for inverse, total, old, new in zip((mass, mass, cloth, cable), totals, states,
                                        (linear, spin, fabric, wire), strict=True):
        fixed = inverse == 0
        reactions.append(np.where(fixed[..., None], -total, 0))
        new[fixed] = old[fixed]
    return JointResult(initial, response, paired | missing.any(-1), impulses, *totals, *reactions,
                       linear, spin, fabric, wire)
