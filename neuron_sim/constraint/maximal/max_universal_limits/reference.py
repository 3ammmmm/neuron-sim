"""Universal joint step with two bounded material angles."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.constraint.maximal.maximal_universal_joint import reference as maximal_universal_joint


class UniversalLimitsResult(NamedTuple):
    coordinate: np.ndarray
    speed: np.ndarray
    active: np.ndarray
    bias: np.ndarray
    impulse: np.ndarray
    joint_impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    no_response: np.ndarray


def _coordinates(axes, markers, reference):
    first, second = axes[:, 0], axes[:, 1]
    normal = np.cross(first, second)
    square = np.sum(normal * normal, axis=-1)
    dual = np.stack((np.cross(second, normal), np.cross(normal, first)), axis=1)
    sine = -np.sum(markers * normal[:, None], axis=-1)
    cosine = np.sum(markers * dual[:, ::-1], axis=-1)
    eps = np.finfo(axes.dtype).eps
    regular = (square > eps) & ((sine**2 + cosine**2) > eps * square[:, None]).all(axis=1)
    angle = np.arctan2(sine, cosine)
    turns = np.floor((reference - angle + np.pi) / (2 * np.pi))
    gradient = dual / np.where(regular, square, 1)[:, None, None]
    return angle + turns * (2 * np.pi), gradient, regular


def run(xpos, xquat, local_anchor, local_axis, velocity, omega, inv_inertia, inv_mass,
        limits, reference, beta, dt, valid, iterations=8, local_zero=None) -> UniversalLimitsResult:
    """Project incoming world COM twists, then advance once with the final velocities.

    Body fields follow maximal_universal_joint.run. local_zero gives each
    body's local direction of the opposite axis at zero (default: aligned
    frames). Angle 0 measures zero to axis 1 about axis 0, angle 1 measures
    axis 0 to zero about axis 1. Both use omega1 - omega0 and the nearest
    branch to reference (nenv, 2), choosing positive pi on ties.

    limits, active, inward bias and nonnegative impulse have shape (nenv,
    axis, lower/upper). Fixed sweeps start at zero, eliminating the four
    bilateral rows exactly. Disabled, singular or rank-deficient pairs keep
    their input state and return zero diagnostics. Prescribed ends (both
    inverse fields zero) contribute their twist but never advance.
    """
    dtype = xpos.dtype
    count = len(xpos)
    limits = np.broadcast_to(np.asarray(limits, dtype=dtype), (count, 2, 2))
    reference = np.broadcast_to(np.asarray(reference, dtype=dtype), (count, 2))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (count,))
    beta = np.broadcast_to(np.asarray(beta, dtype=dtype), (count,))
    valid = np.broadcast_to(valid, (count,))
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    if np.any(valid & ~(limits[..., 0] <= limits[..., 1]).all(axis=1)):
        raise ValueError('expected ordered limits')
    joint = maximal_universal_joint.run(xpos, xquat, local_anchor, local_axis, velocity, omega,
                                        inv_inertia, inv_mass, beta, dt, valid)
    if local_zero is None:
        local_zero = local_axis[:, ::-1]
    zero, length = _math.normalize_with_norm(np.asarray(local_zero, dtype=dtype))
    angle, gradient, regular = _coordinates(joint.axes, _math.rotate(zero, xquat), reference)
    enabled = regular & ~joint.no_response & (length >= 1e-15).all(axis=-1)
    gap = np.stack((angle - limits[..., 0], limits[..., 1] - angle), axis=-1)
    active = (gap <= 0) & enabled[:, None, None]

    angular = np.stack((-gradient, gradient), axis=2)
    spin = np.einsum('ebij,erbj->erbi', inv_inertia, angular)
    joint_rows = joint.jacobian.reshape(count, 4, 2, 6)
    coupling = np.einsum('ekbi,erbi->ekr', joint_rows[..., 3:], spin)
    compensation = np.linalg.solve(np.where(enabled[:, None, None], joint.response, np.eye(4, dtype=dtype)),
                                   coupling)
    direct = np.einsum('ekbi,erbi->ekr', angular, spin)
    reduced = direct - coupling.swapaxes(1, 2) @ compensation
    used = active.any(axis=-1)
    scale = np.max(np.diagonal(direct, axis1=1, axis2=2) * used, axis=1)
    restricted = np.where(used[:, :, None] & used[:, None, :], reduced,
                          np.eye(2, dtype=dtype) * scale[:, None, None])
    enabled &= ~used.any(axis=1) | (np.linalg.eigvalsh(restricted)[:, 0] > 2 * np.finfo(dtype).eps * scale)
    active &= enabled[:, None, None]
    gain = np.divide(beta, dt, where=enabled, out=np.zeros_like(beta))
    bias = np.where(active, -gap, 0) * gain[:, None, None]
    speed = np.einsum('erbi,ebi->er', angular, omega)
    projected = np.einsum('erbi,ebi->er', angular, joint.omega)
    impulse = np.zeros_like(gap)
    net = np.zeros_like(speed)
    for _ in range(iterations):
        for axis in range(2):
            for side, sign in enumerate((1, -1)):
                rate = projected[:, axis] + np.sum(reduced[:, axis] * net, axis=1)
                residual = bias[:, axis, side] - sign * rate
                change = np.divide(residual, reduced[:, axis, axis], where=active[:, axis, side],
                                   out=np.zeros_like(rate))
                previous = impulse[:, axis, side]
                updated = np.maximum(0, previous + change)
                net[:, axis] += sign * (updated - previous)
                impulse[:, axis, side] = updated

    correction = -np.einsum('ekr,er->ek', compensation, net)
    reaction = np.einsum('ekbi,ek->ebi', joint_rows, correction)
    linear = joint.velocity + inv_mass[..., None] * reaction[..., :3]
    rotation = joint.omega + np.einsum('ebij,ebj->ebi', inv_inertia, reaction[..., 3:])
    rotation += np.einsum('erbi,er->ebi', spin, net)
    dynamic = (inv_mass != 0) | np.any(inv_inertia != 0, axis=(-2, -1))
    mask = (enabled[:, None] & dynamic)[..., None]
    step = np.where(enabled, dt, 0)[:, None]
    direction, magnitude = _math.normalize_with_norm(rotation)
    delta = _math.axis_angle_to_quat(direction, magnitude * step)
    orientation = _math.normalize(_math.quat_mul(delta, xquat))
    return UniversalLimitsResult(
        np.where(enabled[:, None], angle, 0), np.where(enabled[:, None], speed, 0), active, bias, impulse,
        np.where(enabled[:, None], joint.impulse + correction, 0), np.where(mask, linear, velocity),
        np.where(mask, rotation, omega), np.where(mask, xpos + step[..., None] * linear, xpos),
        np.where(mask, orientation, xquat), ~enabled)
