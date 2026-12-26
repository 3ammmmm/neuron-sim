"""Implicit lateral tracking of an open polyline with unilateral end stops."""

from typing import NamedTuple

import numpy as np

from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd


class PathResult(NamedTuple):
    valid: np.ndarray
    segment: np.ndarray
    arc: np.ndarray
    closest: np.ndarray
    tangent: np.ndarray
    lateral_error: np.ndarray
    endpoint: np.ndarray
    unlimited_force: np.ndarray
    qfrc_actuator: np.ndarray
    qacc: np.ndarray
    qvel: np.ndarray


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _claim(position, path, previous_segment, previous_arc, enabled):
    start, end = path[:, :-1], path[:, 1:]
    edge = end - start
    squared = _dot(edge, edge)
    usable = squared > 0
    length = np.sqrt(squared)
    fraction = np.clip(_dot(position[:, None] - start, edge) / np.where(usable, squared, 1), 0, 1)
    points = np.where((fraction == 1)[..., None], end, start + fraction[..., None] * edge)
    offset = points - position[:, None]
    distance = np.where(usable, _dot(offset, offset), np.inf)
    prefix = np.cumsum(length, axis=1)
    arcs = np.pad(prefix[:, :-1], ((0, 0), (1, 0))) + fraction * length
    tied = usable & (distance == distance.min(axis=1, keepdims=True))
    prior = np.arange(edge.shape[1]) == previous_segment[:, None]
    tied &= prior | ~np.any(tied & prior, axis=1, keepdims=True)
    score = np.abs(arcs - previous_arc[:, None])
    index = np.argmin(np.where(tied, score, np.inf), axis=1)
    rows = np.arange(position.shape[0])
    valid = enabled & usable.any(axis=1)
    tangent = edge[rows, index] / np.where(valid, length[rows, index], 1)[:, None]
    tangent = np.where(valid[:, None], tangent, 0)
    closest = np.where(valid[:, None], points[rows, index], 0)
    arc = np.where(valid, arcs[rows, index], 0)
    first = index == usable.argmax(axis=1)
    last = index == usable.shape[1] - 1 - usable[:, ::-1].argmax(axis=1)
    return valid, np.where(valid, index, -1), arc, closest, tangent, first, last


def step(xpos, path, jacp, qvel, mass_response, kp, kd, timestep, previous_segment=-1, previous_arc=0,
         force_min=-np.inf, force_max=np.inf, enabled=True) -> PathResult:
    """Track one point per environment; jacp stores J.T (nenv, nv, 3).

    path broadcasts to (nenv, npoint, 3), xpos to (nenv, 3), gains, dt,
    enable and history to (nenv,), joint bounds to qvel's (nenv, nv).
    Symmetric PSD inverse mass determines float32/64 precision. Feed back
    segment (original edge index) and arc from the current projection. For
    equal distances retain the previous edge, then prefer the nearest arc,
    then the lowest index. Disabled or collapsed paths clear history (-1, 0).

    Freeze the frame through the step. Only the outer ends of the first/last
    usable edges limit travel. Test the unconstrained end velocity; damp only
    excess speed beyond the travel available in dt. An active stop (-1 start,
    +1 finish) joins the lateral solve. Clip joint forces once, without refit.
    """
    mass = np.asarray(mass_response)
    dtype = mass.dtype
    if mass.ndim != 3 or dtype not in (np.float32, np.float64):
        raise ValueError("Expected a float32/64 inverse mass batch")
    nenv, nv = mass.shape[:2]

    def batch(value, *shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (nenv, *shape))

    position = batch(xpos, 3)
    path = np.asarray(path, dtype=dtype)
    if path.ndim not in (2, 3) or path.shape[-2] < 2 or path.shape[-1] != 3:
        raise ValueError("Expected at least two 3D path points")
    path = batch(path, *path.shape[-2:])
    jacp = np.asarray(jacp, dtype=dtype)
    qvel = np.asarray(qvel, dtype=dtype)
    if jacp.shape != (nenv, nv, 3) or qvel.shape != (nenv, nv):
        raise ValueError("Incompatible jacp or qvel shape")
    lower, upper = batch(force_min, nv), batch(force_max, nv)
    if np.any(lower > upper):
        raise ValueError("Expected ordered joint force limits")
    kp, kd, dt = batch(kp), batch(kd), batch(timestep)
    valid, segment, arc, closest, tangent, first, last = _claim(
        position, path, np.broadcast_to(previous_segment, (nenv,)), batch(previous_arc),
        np.broadcast_to(np.asarray(enabled, dtype=bool), (nenv,)))
    axis = np.eye(3, dtype=dtype)[np.argmin(np.abs(tangent), axis=1)]
    normal = np.cross(tangent, axis)
    normal /= np.where(valid, np.linalg.norm(normal, axis=1), 1)[:, None]
    frame = np.stack((normal, np.cross(tangent, normal), tangent), axis=2)
    local = jacp @ frame
    error = ((closest - position)[:, None] @ frame)[:, 0]
    error[:, 2] = 0
    lateral = (frame @ error[..., None])[..., 0]

    def solve(stop, speed):
        gain = np.column_stack((valid, valid, stop))
        return task_position_pd.step(
            0, local[:, None], qvel, mass, error[:, None], speed[:, None],
            (gain * kp[:, None])[:, None], (gain * kd[:, None])[:, None], dt)

    speed = np.zeros_like(error)
    _, _, raw, accel, active = solve(np.zeros_like(valid), speed)
    free = _dot(local[:, :, 2], qvel + dt[:, None] * accel)
    start = _dot(path[:, 0] - position, tangent)
    finish = _dot(path[:, -1] - position, tangent)
    slope = kd + dt * kp
    start_speed = np.minimum(start, 0) / dt
    finish_speed = np.maximum(finish, 0) / dt
    low = first & (kp * start + kd * start_speed > slope * free)
    high = last & (kp * finish + kd * finish_speed < slope * free)
    stop = valid & (low | high)
    if np.any(stop):
        error[:, 2] = np.where(low, start, finish)
        speed[:, 2] = np.where(low, start_speed, finish_speed)
        _, _, raw, _, active = solve(stop, speed)
    endpoint = np.where(active[:, 0, 2], np.where(low, -1, 1), 0)
    driven = np.any(active & (local != 0), axis=2)
    submitted = np.where(driven, np.clip(raw, lower, upper), 0)
    qacc = (mass @ submitted[..., None])[..., 0]
    return PathResult(valid, segment, arc, closest, tangent, lateral, endpoint, raw, submitted, qacc,
                      qvel + dt[:, None] * qacc)
