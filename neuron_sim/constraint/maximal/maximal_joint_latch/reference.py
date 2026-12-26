"""Bilateral latch on the free axis of a maximal-coordinate hinge or slide."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math


class JointLatchResult(NamedTuple):
    locked: np.ndarray
    captured: np.ndarray
    target: np.ndarray
    coordinate: np.ndarray
    error: np.ndarray
    speed: np.ndarray
    response: np.ndarray
    impulse: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    no_response: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def run(xpos, xquat, local_anchor, velocity, omega, inv_inertia, inv_mass, local_axis, hinge,
        lock, beta, dt, valid=True, was_locked=False, target=0, reset=False) -> JointLatchResult:
    """Capture on entry and project the current pair velocities without integrating.

    Pass the previous locked and target as was_locked and target. Release or
    invalidation clears both; reset forgets history before sampling lock.
    A zero response does not release the latch. Scalars broadcast to (nenv,).

    COM vectors are (nenv, 2, 3), unit quaternions wxyz, anchors local,
    velocities and inverse inertias world-space. Body 0 carries local_axis
    (unit). Hinge twist is nearest the held target, otherwise in (-pi, pi].
    Slide projects anchor 1 minus anchor 0 onto the rotating axis. Only the
    extra scalar row is solved; speed and response are pre-impulse values.
    """
    dtype = xpos.dtype
    fields = (xquat, local_anchor, velocity, omega, inv_inertia, inv_mass)
    if dtype not in (np.float32, np.float64) or any(field.dtype != dtype for field in fields):
        raise ValueError('expected matching float32 or float64 body arrays')
    batch = (len(xpos),)
    flags = [np.broadcast_to(flag, batch) for flag in (hinge, lock, valid, was_locked, reset)]
    if any(flag.dtype != np.bool_ for flag in flags):
        raise ValueError('expected boolean joint and latch flags')
    hinge, lock, valid, was_locked, reset = flags
    beta, dt, target = (np.broadcast_to(np.asarray(value, dtype=dtype), batch) for value in (beta, dt, target))
    if np.any(valid & (dt <= 0)):
        raise ValueError('expected positive dt')
    locked = valid & lock
    held = locked & was_locked & ~reset
    captured = locked & ~held

    local_axis = np.broadcast_to(np.asarray(local_axis, dtype=dtype), batch + (3,))
    axis = _math.rotate(local_axis, xquat[:, 0])
    arm = _math.rotate(local_anchor, xquat)
    reach = xpos[:, 1] - xpos[:, 0] + arm[:, 1]
    slide = _dot(axis, reach - arm[:, 0])
    relative = _math.quat_mul(_math.quat_inv(xquat[:, 0]), xquat[:, 1])
    real = relative[:, 0]
    axial = _dot(relative[:, 1:], local_axis)
    twist = 2 * np.arctan2(np.where(real < 0, -axial, axial), np.abs(real))
    twist = np.where(real == 0, np.pi, twist)
    gap = twist - np.where(held & hinge, target, 0)
    period = dtype.type(2 * np.pi)
    shift = np.where(gap > np.pi, -period, np.where(gap <= -np.pi, period, 0))
    coordinate = np.where(hinge, twist + shift, slide)
    target = np.where(held, target, np.where(captured, coordinate, 0))
    error = np.where(held, coordinate - target, 0)

    linear = np.where(hinge[:, None], 0, axis)
    start = np.where(hinge[:, None], axis, np.cross(reach, axis))
    end = np.where(hinge[:, None], axis, np.cross(arm[:, 1], axis))
    angular = np.stack((-start, end), axis=1)
    spin = np.einsum('ebij,ebj->ebi', inv_inertia, angular)
    speed = _dot(linear, velocity[:, 1] - velocity[:, 0]) + _dot(angular, omega).sum(axis=1)
    response = inv_mass.sum(axis=1) * _dot(linear, linear) + _dot(angular, spin).sum(axis=1)
    solve = locked & (response > 0)
    bias = np.divide(beta * error, dt, out=np.zeros_like(speed), where=solve)
    impulse = np.divide(-speed - bias, response, out=np.zeros_like(speed), where=solve)
    push = linear * impulse[:, None]
    move = inv_mass[..., None] * np.stack((-push, push), axis=1)
    turn = spin * impulse[:, None, None]
    return JointLatchResult(locked, captured, target, coordinate, error, speed, response, impulse,
                            np.where(move == 0, velocity, velocity + move),
                            np.where(turn == 0, omega, omega + turn), ~solve)
