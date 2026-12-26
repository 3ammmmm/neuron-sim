"""Constant-rate backlash and presliding on one transmission branch."""

from typing import NamedTuple

import numpy as np


class ReversalResult(NamedTuple):
    offset: np.ndarray
    side: np.ndarray
    displacement: np.ndarray
    friction_force: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray
    dissipation: np.ndarray


def _segment(start, length, direction, distance, stiffness, drag):
    """Exact bristle update and signed friction work over engaged travel."""
    target = direction * distance
    exponent = -length / np.where(distance > 0, distance, 1)
    weight = -np.expm1(exponent)
    end = np.exp(exponent) * start + weight * target
    integral = target * length + (start - target) * distance * weight
    return end, stiffness * direction * integral + drag * length


def advance(offset, velocity, command, side, displacement, timestep, gap, stiffness,
            static_friction, dynamic_friction, stribeck_velocity, viscous, actuator_moment,
            *, reset=False) -> ReversalResult:
    """Advance (nenv, nu) input-minus-output offsets at fixed relative velocity.

    Feed offset, side and displacement back each frame. Model vectors are (nu,);
    actuator_moment is (nenv, nu, nv). Boolean reset clears per-environment
    history before stepping. All real arrays share float32 or float64.

    A departing flank unloads up to the half-gap boundary, dissipating its
    remaining bristle energy on release. Free travel does no work. A new
    flank starts unstrained and advances only over the remaining travel.
    At exact touch, approach engages, departure releases, rest keeps matching
    history. Zero gap is bilateral and never releases, even on reversal.

    Sample command minus friction at frame end, rejecting tension at each
    unilateral flank. Dissipation is frame friction work less the change in
    stored energy k*z**2/2, not endpoint power times the full timestep.
    """
    dtype = offset.dtype
    nenv, nu = offset.shape
    model = gap, stiffness, static_friction, dynamic_friction, stribeck_velocity, viscous
    if dtype not in (np.float32, np.float64) or any(
            field.dtype != dtype or not np.isfinite(field).all()
            for field in (offset, velocity, command, displacement, actuator_moment, *model)):
        raise ValueError('expected finite matching float32 or float64 arrays')
    if (any(field.shape != offset.shape for field in (velocity, command, side, displacement))
            or actuator_moment.ndim != 3 or actuator_moment.shape[:2] != offset.shape
            or any(field.shape != (nu,) for field in model)):
        raise ValueError('inconsistent drive shapes')
    if not np.issubdtype(side.dtype, np.integer) or np.any((side < -1) | (side > 1)):
        raise ValueError('expected integer sides -1, 0, 1')
    dt = np.asarray(timestep, dtype=dtype)
    if (dt.ndim or not np.isfinite(dt) or dt < 0 or np.any(gap < 0) or np.any(stiffness <= 0)
            or np.any(stribeck_velocity <= 0) or np.any(viscous < 0)
            or np.any(dynamic_friction < 0) or np.any(static_friction < dynamic_friction)):
        raise ValueError('invalid timestep, gap or friction parameters')
    reset = np.broadcast_to(reset, (nenv,))
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')

    previous = np.where(reset[:, None], 0, side)
    direction = np.sign(velocity)
    end = offset + dt * velocity
    flank = np.sign(end)
    touching = (flank * velocity > 0) | ((velocity == 0) & (previous == flank))
    engaged = (np.abs(end) > gap) | ((np.abs(end) == gap) & touching)
    bilateral = gap == 0
    next_side = np.where(bilateral & (end == 0), np.where(velocity == 0, previous, direction),
                         np.where(engaged, flank, 0)).astype(np.int8)

    limit = dynamic_friction + (static_friction - dynamic_friction) * np.exp(-np.square(velocity / stribeck_velocity))
    distance = limit / stiffness
    drag = viscous * np.abs(velocity)
    matched = bilateral | (previous * offset >= gap)
    start = np.where(matched & ~reset[:, None] & (distance > 0), displacement, 0)
    continuous = bilateral | (next_side * offset >= gap)
    length = dt * np.abs(velocity)
    departing = np.where(continuous, 0, np.clip(-direction * offset - gap, 0, length))
    arriving = np.where(continuous, length, np.clip(direction * end - gap, 0, length))
    _, old_work = _segment(start, departing, direction, distance, stiffness, drag)
    state, work = _segment(np.where(continuous, start, 0), arriving, direction, distance, stiffness, drag)
    loss = np.maximum(0, old_work + work + 0.5 * stiffness * (start - state) * (start + state))

    friction = np.where(bilateral | engaged, stiffness * state + viscous * velocity, 0)
    net = command - friction
    force = np.where(bilateral | (next_side * net > 0), net, 0)
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return ReversalResult(end, next_side, state, friction, force, load, loss)
