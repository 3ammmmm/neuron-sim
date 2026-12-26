"""Batched five-row screw projection in maximal coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class ScrewResult(NamedTuple):
    anchors: np.ndarray
    axes: np.ndarray
    displacement: np.ndarray
    angle: np.ndarray
    error: np.ndarray
    relative_velocity: np.ndarray
    bias: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, lead, reference, previous_angle, velocity, omega,
        inv_inertia, inv_mass, beta, dt, valid) -> ScrewResult:
    """Project one pair per environment, without integrating or mutating inputs.

    Vectors are (nenv, 2, 3), unit wxyz poses (nenv, 2, 4). Local anchors
    are COM offsets. Velocities and PSD inverse inertias (nenv, 2, 3, 3)
    are world-space. Zero inverse mass (nenv, 2) and inertia prescribe motion.
    Scalar parameters and boolean valid broadcast to (nenv,).

    Each local axis uses _math.orthogonals for its zero-angle tangents.
    Twist of frame 1 relative to 0 is unwrapped nearest previous_angle
    (radians, positive half-turn tie); feed back angle between steps with
    less than pi twist change. Start with previous_angle = reference if
    near the zero-displacement pose. Signed lead is distance per full turn.

    Rows: anchor separation and axis 1 projected onto frame 0 tangents,
    then axial separation minus lead * (angle - reference) / (2*pi).
    Invalid, degenerate, opposite-hemisphere or rank-deficient pairs keep
    their velocities with zero bias and impulse and no_response set.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    lead, reference, previous_angle, beta, dt = (
        np.broadcast_to(np.asarray(value, dtype=dtype), batch)
        for value in (lead, reference, previous_angle, beta, dt)
    )
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    separation = anchors[:, 1] - anchors[:, 0]
    unit, length = _math.normalize_with_norm(local_axis)
    frame = np.stack((*_math.orthogonals(unit), unit), axis=2)
    world = _math.rotate(frame, xquat[:, :, None])
    axes = world[:, :, 2]
    basis = world[:, 0]
    rotation = basis @ world[:, 1].swapaxes(1, 2)
    principal = np.arctan2(rotation[:, 1, 0] - rotation[:, 0, 1], rotation[:, 0, 0] + rotation[:, 1, 1])
    turns = np.floor((previous_angle - principal) / (2 * np.pi) + 0.5)
    angle = principal + turns * (2 * np.pi)
    pitch = lead / (2 * np.pi)
    offset = np.einsum('eij,ej->ei', basis, separation)
    displacement = offset[:, 2]
    gap = displacement - pitch * (angle - reference)
    error = np.column_stack((offset[:, :2], rotation[:, :2, 2], gap))

    aligned = rotation[:, 2, 2] > np.sqrt(np.finfo(dtype).eps)
    twist = axes.sum(axis=1) / np.where(aligned, 1 + rotation[:, 2, 2], 1)[:, None]
    linear = np.zeros((len(xpos), 5, 3), dtype=dtype)
    linear[:, :2] = basis[:, :2]
    linear[:, 4] = axes[:, 0]
    lever = arm.copy()
    lever[:, 0] += separation
    angular = np.cross(lever[:, :, None], linear[:, None])
    angular[:, :, 2:4] = np.cross(axes[:, 1:2], basis[:, :2])[:, None]
    angular[:, :, 4] -= (pitch[:, None] * twist)[:, None]
    speeds = np.einsum('eij,ebj->ebi', linear, velocity) + np.einsum('ebij,ebj->ebi', angular, omega)
    relative = speeds[:, 1] - speeds[:, 0]
    response = inv_mass.sum(axis=1)[:, None, None] * (linear @ linear.swapaxes(1, 2))
    response += (angular @ inv_inertia @ angular.swapaxes(2, 3)).sum(axis=1)

    translation = np.any(inv_mass > 0, axis=1)
    rotations = np.linalg.matrix_rank(inv_inertia, hermitian=True).sum(axis=1)
    enough_dofs = 3 * translation + rotations >= 5
    spectrum = np.linalg.eigvalsh(response)
    full_rank = spectrum[:, 0] > 5 * np.finfo(dtype).eps * spectrum[:, -1]
    active = valid & aligned & (length >= 1e-15).all(axis=1) & enough_dofs & full_rank
    identity = np.eye(5, dtype=dtype)
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    active &= ~failed
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=active)
    bias = gain[:, None] * error
    rhs = np.where(active[:, None], -relative - bias, 0)
    impulse = _chol.solve(np.where(active[:, None, None], lower, identity), rhs)
    pair = np.stack((-impulse, impulse), axis=1)
    force = np.einsum('eij,ebi->ebj', linear, pair)
    torque = np.einsum('ebij,ebi->ebj', angular, pair)
    updated = velocity.copy()
    spin = omega.copy()
    movable = active[:, None] & (inv_mass > 0)
    rotatable = active[:, None] & np.any(inv_inertia != 0, axis=(2, 3))
    np.add(velocity, inv_mass[..., None] * force, out=updated, where=movable[..., None])
    np.add(omega, np.einsum('ebij,ebj->ebi', inv_inertia, torque), out=spin, where=rotatable[..., None])
    return ScrewResult(anchors, axes, displacement, angle, error, relative, bias, response, impulse,
                       updated, spin, ~active)
