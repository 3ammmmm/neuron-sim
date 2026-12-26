"""Independent distance and planar-body projection ledgers.

All nodes are valid and active distances stay separated. The body can rotate
about world Z only, so the attachment response is diagonal plus rank one.
Impulses include support reactions even when the corresponding mobility is zero.
"""

import numpy as np


def distance(data, seed):
    step = float(data['timestep'])
    start = data['position'].astype(float)
    mass = data['inv_mass'].astype(float)
    velocity = data['velocity'].astype(float) + step * data['acceleration']
    predicted = start + step * np.where(mass[..., None] > 0, velocity, 0)
    points = predicted.copy()
    total = np.zeros_like(seed, dtype=float)
    pairs = data['endpoints']
    mobility = mass[:, pairs].sum(-1)
    solved = data['constraint_valid'] & (mobility > 0)
    alpha = data['compliance'].astype(float) / step**2
    for sweep in range(data['iterations'] + 1):
        direction = np.zeros((*seed.shape, 3))
        rhs = np.zeros_like(total)
        increment = np.zeros_like(total)
        for slot, (left, right) in enumerate(pairs):
            separation = points[:, left] - points[:, right]
            length = np.linalg.norm(separation, axis=-1)
            direction[:, slot] = separation / length[:, None]
            rhs[:, slot] = data['rest_length'][:, slot] - length - alpha[:, slot] * total[:, slot]
            change = (rhs[:, slot] / (mobility[:, slot] + alpha[:, slot]) if sweep
                      else seed[:, slot])
            increment[:, slot] = np.where(solved[:, slot], change, 0)
            offset = direction[:, slot] * increment[:, slot, None]
            points[:, left] += mass[:, left, None] * offset
            points[:, right] -= mass[:, right, None] * offset
        total += increment
        yield dict(predicted_position=predicted, position=points.copy(), velocity=(points - start) / step,
                   valid=solved, multiplier=total.copy(), delta=increment, direction=direction,
                   impulse=direction * increment[..., None] / step, coefficient=mobility + alpha, rhs=rhs)


def yaw(quat):
    return 2 * np.arctan2(quat[..., 3].astype(float), quat[..., 0].astype(float))


def quaternion(angle):
    zero = np.zeros_like(angle)
    return np.stack((np.cos(angle / 2), zero, zero, np.sin(angle / 2)), axis=-1)


def arm_at(anchor, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.stack((cosine * anchor[..., 0] - sine * anchor[..., 1],
                     sine * anchor[..., 0] + cosine * anchor[..., 1], anchor[..., 2]), axis=-1)


def exchange(data):
    """Two eccentric attachments on one body, solved by Sherman-Morrison."""
    step = float(data['timestep'])
    mass = data['inv_mass'].astype(float)
    points = np.where(mass[..., None] > 0, data['predicted_position'], data['position']).astype(float)
    body = data['body_inv_mass'][:, 0].astype(float)
    inertia = data['inv_inertia'][:, 0, 2, 2].astype(float)
    center = np.where(body[:, None] > 0, data['predicted_xpos'][:, 0], data['xpos'][:, 0]).astype(float)
    initial = yaw(data['xquat'][:, 0])
    angle = np.where(inertia > 0, yaw(data['predicted_xquat'][:, 0]), initial)
    anchor = data['local_anchor'].astype(float)
    weights = data['weights'].astype(float)
    bindings = data['bindings']
    linear = body[:, None] + (mass[:, bindings] * weights**2).sum(-1)
    alpha = data['compliance'].astype(float) / step**2
    active = data['constraint_valid']
    solved = active & (linear > 0)
    shape = (len(body), data['iterations'], len(bindings))
    delta = np.zeros((*shape, 3))
    shift = np.zeros((*shape, bindings.shape[1], 3))
    spin = np.zeros_like(delta)
    torque = np.zeros_like(delta)
    rhs = np.zeros_like(delta)
    response = np.zeros((*shape, 3, 3))
    total = np.zeros_like(anchor)
    for sweep in range(data['iterations']):
        for slot, nodes in enumerate(bindings):
            key = (slice(None), sweep, slot)
            arm = arm_at(anchor[:, slot], angle)
            tangent = np.cross([0., 0., 1.], arm)
            diagonal = linear[:, slot] + alpha[:, slot]
            matrix = (linear[:, slot, None, None] * np.eye(3)
                      + inertia[:, None, None] * tangent[:, :, None] * tangent[:, None, :])
            response[key] = matrix * active[:, slot, None, None]
            material = (points[:, nodes] * weights[:, slot, :, None]).sum(1)
            rhs[key] = center + arm - material - alpha[:, slot, None] * total[:, slot]
            scale = inertia * (rhs[key] * tangent).sum(-1) / (diagonal + inertia * (tangent**2).sum(-1))
            change = (rhs[key] - scale[:, None] * tangent) / diagonal[:, None]
            delta[key] = np.where(solved[:, slot, None], change, 0)
            total[:, slot] += delta[key]
            shift[key] = (weights[:, slot] * mass[:, nodes])[..., None] * delta[key][:, None]
            points[:, nodes] += shift[key]
            center -= body[:, None] * delta[key]
            torque[key] = np.cross(arm, -delta[key] / step)
            spin[key][:, 2] = step * inertia * torque[key][:, 2]
            angle += spin[key][:, 2]
    omega = np.zeros_like(center)
    omega[:, 2] = (angle - initial) / step
    return dict(position=points, velocity=(points - data['position']) / step, xpos=center[:, None],
                xquat=quaternion(angle)[:, None], body_velocity=(center[:, None] - data['xpos']) / step,
                omega=omega[:, None], multiplier=total, multiplier_history=delta.cumsum(1),
                material_anchor=(points[:, bindings] * weights[..., None]).sum(2) * active[..., None],
                rigid_anchor=(center[:, None] + arm_at(anchor, angle[:, None])) * active[..., None],
                delta_multiplier=delta, correction=shift, translation=-body[:, None, None, None] * delta,
                rotation=spin, response=response, impulse=-delta / step, angular_impulse=torque,
                solved=solved, rhs=rhs, system=response + alpha[:, None, :, None, None] * np.eye(3))
