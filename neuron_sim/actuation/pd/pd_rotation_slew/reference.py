"""Ball-joint reference shaping with angular limits in the fixed parent frame."""

from typing import NamedTuple

import numpy as np

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.pd.implicit_pd_ball import reference as implicit_pd_ball
from neuron_sim.actuation.pd.pd_target_shaping import reference as pd_target_shaping


class StepResult(NamedTuple):
    target_qpos: np.ndarray
    target_qvel: np.ndarray
    rotation_error: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    valid: np.ndarray
    history: tuple[np.ndarray, np.ndarray]


def _unit(value, count, dtype):
    quat, valid = implicit_pd_ball._orientation(value, count, dtype)
    if not valid.all():
        raise ValueError("Expected finite nonzero orientations")
    return _math.normalize(quat)


def step(inertia, qpos, qvel, command, previous_qpos, previous_qvel, kp, kd, timestep,
         velocity_max, acceleration_max, *, reset=False, force_min=-np.inf, force_max=np.inf,
         enabled=True, qfrc_applied=0):
    """Advance a wxyz reference and solve feedback as in implicit_pd_ball.step.

    Reference velocities (including history) are parent-frame vectors. Limits
    bound Euclidean norms, not components. Limits, timestep and reset are
    scalar or per environment. Start with an in-range velocity; reset rows
    instead take measured orientation and zero reference velocity this step.
    Feed history back as previous_qpos, previous_qvel. The per-axis enabled
    mask affects only local feedback, not the reference trajectory.

    Plan discrete braking along the shortest arc in the parent frame
    (half-turn convention of implicit_orientation_pd). A sudden change can leave too
    little room to stop; preserve the acceleration bound rather than snap.
    """
    inertia = np.asarray(inertia)
    dtype = inertia.dtype
    if inertia.ndim != 3 or inertia.shape[1:] != (3, 3) or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32 or float64 batch of 3x3 inertia matrices")
    count = len(inertia)

    def column(value, kind=dtype):
        value = np.asarray(value, dtype=kind)
        return np.broadcast_to(value[:, None] if value.ndim == 1 else value, (count, 1))

    dt, vmax, amax = map(column, (timestep, velocity_max, acceleration_max))
    if not all(np.isfinite(value).all() for value in (dt, vmax, amax)) or np.any((dt <= 0) | (vmax < 0) | (amax < 0)):
        raise ValueError("Expected a positive timestep and nonnegative finite limits")
    reset = column(reset, bool)
    current = _unit(qpos, count, dtype)
    previous = _unit(np.where(reset, current, np.asarray(previous_qpos, dtype=dtype)), count, dtype)
    goal = _unit(np.where(reset, current, np.asarray(command, dtype=dtype)), count, dtype)
    velocity = np.broadcast_to(np.asarray(previous_qvel, dtype=dtype), (count, 3))
    velocity = np.where(reset, 0, velocity)
    speed = np.hypot.reduce(velocity, axis=1, keepdims=True)
    if not np.isfinite(speed).all() or np.any(speed > vmax * (1 + 4 * np.finfo(dtype).eps)):
        raise ValueError("Expected finite in-range previous angular velocity")

    error = implicit_orientation_pd._world_error(previous, goal)
    axis, angle = _math.normalize_with_norm(error)
    angle = angle[:, None]
    approach = pd_target_shaping._approach(angle, dt, -amax, amax)
    desired = axis * np.minimum(approach, vmax)
    change = desired - velocity
    distance = np.hypot.reduce(change, axis=1, keepdims=True)
    budget = dt * amax
    fraction = np.divide(budget, distance, out=np.ones_like(distance), where=distance > budget)
    target_qvel = np.where(distance > budget, velocity + fraction * change, desired)
    spin, rate = _math.normalize_with_norm(target_qvel)
    increment = _math.axis_angle_to_quat(spin, rate * dt[:, 0])
    advanced = _math.normalize(_math.quat_mul(increment, previous))
    arrives = (approach == angle / dt) & (approach <= vmax) & (distance <= budget)
    goal = np.where(np.sum(goal * advanced, axis=1, keepdims=True) < 0, -goal, goal)
    target = np.where(arrives, goal, advanced)
    target = np.where(np.sum(target * previous, axis=1, keepdims=True) < 0, -target, target)
    target = np.where(reset, current, target)
    target_qvel = np.where(reset, 0, target_qvel)
    feedback = implicit_pd_ball.step(
        inertia, current, qvel, target, _math.rotate(target_qvel, _math.quat_inv(current)),
        kp, kd, qfrc_applied, dt, force_min, force_max, enabled,
    )
    return StepResult(target, target_qvel, *feedback, (target.copy(), target_qvel.copy()))
