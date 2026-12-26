"""Batched backward Euler step for a serial torsional drivetrain."""

from typing import NamedTuple

import numpy as np


class TorsionChainResult(NamedTuple):
    qvel: np.ndarray
    twist: np.ndarray
    load_angle: np.ndarray
    load_velocity: np.ndarray
    load_torque: np.ndarray
    segment_torque: np.ndarray
    support_torque: np.ndarray
    dissipation: np.ndarray


def _node_torque(applied, transmitted):
    torque = applied.copy()
    torque[:, :-1] -= transmitted
    torque[:, 1:] += transmitted
    return torque


def _solve(diagonal, coupling, rhs):
    """Solve the symmetric tridiagonal increment system with off-diagonal -coupling."""
    for node in range(1, diagonal.shape[1]):
        weight = coupling[:, node - 1] / diagonal[:, node - 1]
        diagonal[:, node] -= weight * coupling[:, node - 1]
        rhs[:, node] += weight * rhs[:, node - 1]
    rhs[:, -1] /= diagonal[:, -1]
    for node in range(diagonal.shape[1] - 2, -1, -1):
        rhs[:, node] += coupling[:, node] * rhs[:, node + 1]
        rhs[:, node] /= diagonal[:, node]
    return rhs


def step(qvel, twist, load_angle, end_torque, timestep, inertia, stiffness, damping,
         *, fixed=False, connected=True) -> TorsionChainResult:
    """Advance angular velocities (batch, nodes) and left-minus-right twists (batch, nodes-1).

    Inertia is per node; stiffness and damping are per segment. Signed external
    torques (batch, 2) act on the first and last nodes. The last node's angle
    (batch,) and twists determine all angles. Boolean fixed and connected masks
    broadcast to nodes and segments respectively. Fixed nodes start at rest.
    Open segments track relative motion but transmit no torque or dissipated work.

    Positive segment torque acts on the right node, load_torque excludes external
    torque, and support_torque acts on the chain. Dissipation is per-segment
    damper work at final speed, excluding backward Euler numerical losses.
    """
    dtype = qvel.dtype
    if qvel.ndim != 2 or qvel.shape[1] < 2 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 qvel with at least two nodes')
    nenv, nodes = qvel.shape
    for field, shape in ((qvel, qvel.shape), (twist, (nenv, nodes - 1)), (load_angle, (nenv,)),
                         (end_torque, (nenv, 2)), (inertia, (nodes,)), (stiffness, (nodes - 1,)),
                         (damping, (nodes - 1,))):
        if field.shape != shape or field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError(f'expected finite {dtype} array of shape {shape}')
    if np.any(inertia <= 0) or np.any(stiffness < 0) or np.any(damping < 0):
        raise ValueError('expected positive inertia and nonnegative stiffness and damping')
    dt = np.asarray(timestep, dtype=dtype)
    if dt.ndim or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative scalar timestep')
    fixed = np.broadcast_to(fixed, qvel.shape)
    connected = np.broadcast_to(connected, twist.shape)
    if fixed.dtype != np.bool_ or connected.dtype != np.bool_ or np.any(qvel[fixed] != 0):
        raise ValueError('expected boolean masks and stationary fixed nodes')

    applied = np.zeros_like(qvel)
    applied[:, 0], applied[:, -1] = end_torque.T
    spring = np.where(connected, stiffness, 0)
    damper = np.where(connected, damping, 0)
    feedback = damper + dt * spring
    predicted = spring * twist + feedback * (qvel[:, :-1] - qvel[:, 1:])
    rhs = dt * _node_torque(applied, predicted)
    rhs[fixed] = 0
    coupling = dt * feedback
    diagonal = np.broadcast_to(inertia, qvel.shape).copy()
    diagonal[:, :-1] += coupling
    diagonal[:, 1:] += coupling
    coupling[fixed[:, :-1] | fixed[:, 1:]] = 0
    velocity = qvel + _solve(diagonal, coupling, rhs)
    relative = velocity[:, :-1] - velocity[:, 1:]
    angle = twist + dt * relative
    transmitted = spring * angle + damper * relative
    support = np.where(fixed, -_node_torque(applied, transmitted), 0)
    load = velocity[:, -1]
    return TorsionChainResult(velocity, angle, load_angle + dt * load, load, transmitted[:, -1],
                              transmitted, support, dt * damper * relative**2)
