"""Batched five-row maximal-coordinate slider projection."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.chol import reference as _chol
from neuron_sim.primitives.vector_math import reference as _math


class SliderResult(NamedTuple):
    anchors: np.ndarray
    frame: np.ndarray
    displacement: np.ndarray
    axial_velocity: np.ndarray
    error: np.ndarray
    row_velocity: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    axial_velocity_after: np.ndarray
    residual: np.ndarray
    committed: np.ndarray


def run(xpos, xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass,
        beta, dt, valid) -> SliderResult:
    """Project one pair per environment without advancing either pose.

    Body vectors (nenv, 2, 3) refer to centers of mass. Velocities, spins and
    symmetric inverse inertias (nenv, 2, 3, 3) are world-space. Zero inverse
    mass (nenv, 2) and inverse inertia prescribe an end's input motion.
    Unit wxyz xquat (nenv, 2, 4) maps local to world; the desired orientation
    of end 1 is xquat[:, 0] times refquat (nenv, 4). The nonzero local_axis
    (nenv, 3) defines frame row 0; both transverse rows rotate with end 0.

    Displacement and axial_velocity are the signed anchor separation and
    its initial derivative along row 0. Differentiating the moving frame adds
    -omega0 x gap to relative velocity. Constraint rows are transverse 1, 2
    then world xyz relative spin, with world rotation-vector bias. Residual
    is the returned row speed plus beta/dt times error. beta, positive dt and
    boolean valid broadcast to (nenv,); disabled pairs omit the bias. Disabled
    or numerically singular pairs return zero impulse and unchanged speeds.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, local_axis, refquat, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 arrays')
    batch = (len(xpos),)
    valid = np.broadcast_to(valid, batch)
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), batch)
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), batch)
    if valid.dtype != np.bool_ or np.any(valid & ~(dt > 0)):
        raise ValueError('expected boolean valid and positive dt for participating pairs')
    if np.any(valid & ~np.any(local_axis, axis=-1)):
        raise ValueError('expected a nonzero slide axis')

    arm = _math.rotate(local_anchor, xquat)
    anchors = xpos + arm
    gap = anchors[:, 1] - anchors[:, 0]
    frame = _math.rotate(_math.make_frame(local_axis), xquat[:, :1])
    coordinates = np.einsum('eij,ej->ei', frame, gap)
    target = _math.quat_mul(xquat[:, 0], refquat)
    rotation = _math.rotate(_math.quat_sub(xquat[:, 1], target), target)
    error = np.concatenate((coordinates[:, 1:], rotation), axis=1)

    lever = np.stack((arm[:, 0] + gap, arm[:, 1]), axis=1)

    def rates(linear, spin):
        points = linear + np.cross(spin, lever)
        relative = np.einsum('eij,ej->ei', frame, points[:, 1] - points[:, 0])
        return relative[:, 0], np.concatenate((relative[:, 1:], spin[:, 1] - spin[:, 0]), axis=1)

    axial_velocity, row_velocity = rates(velocity, omega)
    linear = np.zeros((len(xpos), 5, 3), dtype=dtype)
    linear[:, :2] = frame[:, 1:]
    angular = np.cross(lever[:, :, None], linear[:, None])
    angular[:, :, 2:] = np.eye(3, dtype=dtype)
    response = inv_mass.sum(axis=1)[:, None, None] * (linear @ linear.swapaxes(-1, -2))
    response += (angular @ inv_inertia @ angular.swapaxes(-1, -2)).sum(axis=1)

    spectrum = np.linalg.eigvalsh(response)
    active = valid & (spectrum[:, 0] > 5 * np.finfo(dtype).eps * spectrum[:, -1])
    identity = np.eye(5, dtype=dtype)
    lower, failed = _chol.factor(np.where(active[:, None, None], response, identity))
    committed = active & ~failed
    gain = np.divide(beta, dt, out=np.zeros_like(beta), where=valid)
    bias = gain[:, None] * error
    rhs = np.where(committed[:, None], -row_velocity - bias, 0)
    impulse = _chol.solve(np.where(committed[:, None, None], lower, identity), rhs)

    pair = np.stack((-impulse, impulse), axis=1)
    updated = velocity + inv_mass[..., None] * np.einsum('eri,ebr->ebi', linear, pair)
    torque = np.einsum('ebri,ebr->ebi', angular, pair)
    spin = omega + np.einsum('ebij,ebj->ebi', inv_inertia, torque)
    axial_after, final_rows = rates(updated, spin)
    return SliderResult(anchors, frame, coordinates[:, 0], axial_velocity, error, row_velocity, response,
                        impulse, updated, spin, axial_after, final_rows + bias, committed)
