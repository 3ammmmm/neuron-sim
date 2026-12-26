"""Closed-form work ledger for a straight three-node cable and two eccentric links."""

import numpy as np


def dot(first, second):
    return np.sum(first * second, axis=-1)


def cable_work(previous, current, dt):
    """One left-to-right sweep, unit middle mass, prescribed ends, no external load."""
    sign = np.array([-1, 1])
    ends = [0, 2]
    position = current['position'][:, 0, ends, 0].astype(float)
    displacement = position - previous['position'][:, 0, ends, 0]
    travel = sign * (current['arc'][:, 0, ends].astype(float) - previous['arc'][:, 0, ends])
    length = previous['length'][:, 0] + travel
    middle = previous['position'][:, 0, 1, 0].astype(float)
    predicted = middle + dt * previous['velocity'][:, 0, 1, 0].astype(float)
    upper = position[:, 0] + length[:, 0]
    lower = position[:, 1] - length[:, 1]
    after_left = np.minimum(predicted, upper)
    final = np.maximum(after_left, lower)
    tension = np.column_stack((predicted - after_left, final - after_left)) / dt**2
    reaction = sign * tension
    return dict(length=length, actual_change=travel, tension=tension, reaction=reaction,
                middle=final, middle_speed=(final - middle) / dt, speed=displacement / dt,
                support_work=reaction * displacement, material_work=-tension * travel)


def rigid_work(previous, current, args):
    """Resolve by node identity, not link slot. Each body owns one z-rotated anchor."""
    matches = args['target_node'][..., None] == current['node_id'][:, 0, None, :]
    assert np.all(matches.sum(axis=-1) == 1)
    slots = matches.argmax(axis=-1)
    rows = np.arange(len(slots))[:, None]
    nodes = rows, 0, slots
    bodies = rows, args['body_id']
    point = current['position'][nodes].astype(float)
    speed = (point - previous['position'][nodes]) / args['dt']
    quat = args['xquat'][bodies].astype(float)
    angle = 2 * np.arctan2(quat[..., 3], quat[..., 0])
    local = args['anchor'].astype(float)
    arm = local.copy()
    arm[..., 0] = local[..., 0] * np.cos(angle) - local[..., 1] * np.sin(angle)
    arm[..., 1] = local[..., 0] * np.sin(angle) + local[..., 1] * np.cos(angle)
    anchor = args['xpos'][bodies] + arm
    anchor_speed = args['body_velocity'][bodies] + np.cross(args['omega'][bodies], arm)
    delta = anchor - point
    distance = np.sqrt(dot(delta, delta))
    direction = delta / distance[..., None]
    extension = distance - args['rest_length']
    rate = dot(anchor_speed - speed, direction)
    pull = args['stiffness'] * extension + args['damping'] * rate
    tension = np.where(extension > 0, np.maximum(pull, 0), 0)
    force = direction * tension[..., None]
    body_force = np.zeros_like(force)
    torque = np.zeros_like(force)
    body_force[bodies] = -force
    torque[bodies] = np.cross(anchor - args['xpos'][bodies], -force)
    return dict(slots=slots, material=current['arc'][nodes], point=point, point_velocity=speed,
                anchor_position=anchor, anchor_velocity=anchor_speed, tension=tension, point_force=force,
                body_force=body_force, body_torque=torque, point_power=dot(force, speed),
                rigid_power=-dot(force, anchor_speed), link_power=-tension * rate)
