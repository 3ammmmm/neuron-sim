"""Translation-only convex casts by advancing the Minkowski separating plane."""

import numpy as np

from neuron_sim.contact.convex_ccd.shape_query.static import BINDING as BINDING
from neuron_sim.contact.convex_ccd.shape_query.static import ITERATIONS, resolve
from neuron_sim.contact.narrowphase.ellipsoid_ellipsoid_contacts import _closest, _plane_weights


def _dot(first, second):
    return (first * second).sum(-1)


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.where(length > 0, vector / np.where(length > 0, length, 1), np.eye(3, dtype=vector.dtype)[0])


def _support(vertices, direction):
    return vertices[np.arange(len(direction)), _dot(vertices, direction[:, None]).argmax(1)]


def _plane(vertices, radius, offset, velocity, normal):
    leading = _support(vertices, -normal) - radius * normal
    gap = _dot(offset + leading, normal)
    speed = -_dot(velocity, normal)
    time = np.where(gap <= 0, 0, gap / np.where(speed > 0, speed, 1))
    valid = (gap <= 0) | ((speed > 0) & (time <= 1))
    point = offset + leading + time[:, None] * velocity - np.minimum(gap, 0)[:, None] * normal
    return valid, time, point, normal


def _balls(offset, velocity, radius, target_radius):
    speed2 = _dot(velocity, velocity)
    inverse = 1 / np.where(speed2 > 0, speed2, 1)
    center = -_dot(offset, velocity) * inverse
    closest = offset + center[:, None] * velocity
    chord2 = radius * radius - _dot(closest, closest)
    initial = _dot(offset, offset) <= radius * radius
    time = np.where(initial, 0, center - np.sqrt(np.maximum(chord2, 0) * inverse))
    valid = initial | ((speed2 > 0) & (chord2 >= 0) & (time >= 0) & (time <= 1))
    normal = _unit(offset + time[:, None] * velocity)
    return valid, time, target_radius * normal, normal


def _witness(simplex, targets, count):
    origin, second, third = simplex[:, :3].transpose(1, 0, 2)
    edge, side = second - origin, third - origin
    square = _dot(edge, edge)
    fraction = -_dot(origin, edge) / np.where(square > 0, square, 1)
    weights = _plane_weights(origin, edge, side, np.cross(edge, side))
    face = (targets[:, :3] * weights[..., None]).sum(1)
    line = targets[:, 0] + fraction[:, None] * (targets[:, 1] - targets[:, 0])
    return np.where((count == 3)[:, None], face, np.where((count == 2)[:, None], line, targets[:, 0]))


def _cast(first, second, offset, velocity, radius, target_radius):
    rows = np.arange(len(offset))
    time = np.zeros(len(rows), offset.dtype)
    count = np.zeros(len(rows), int)
    simplex = np.zeros((len(rows), 4, 3), offset.dtype)
    targets = np.zeros_like(simplex)
    direction = _unit(offset)
    normal = direction.copy()
    live = np.ones(len(rows), bool)
    hit = np.zeros_like(live)
    tolerance = max(2 * np.finfo(offset.dtype).eps, 1.e-14)
    for _ in range(ITERATIONS):
        if not live.any():
            break
        axis = _unit(direction)
        target = _support(second, axis)
        vertex = offset + _support(first, -axis) - target + time[:, None] * velocity
        gap = _dot(vertex, axis) - radius
        closing = -_dot(axis, velocity)
        outside = gap > tolerance / 2
        live &= ~outside | (closing > 0)
        step = np.where(live & outside, gap / np.where(closing > 0, closing, 1), 0)
        live &= ~outside | (gap <= (1 - time) * closing + tolerance)
        step = np.minimum(step, 1 - time)
        time += step
        normal[live & outside] = axis[live & outside]
        active = rows[live]
        simplex[active, count[live]] = vertex[live]
        targets[active, count[live]] = target[live]
        simplex += (step[:, None] * velocity)[:, None]
        count += live
        projected, keep = _closest(simplex, count)
        order = np.argsort(~keep, axis=1, stable=True)
        simplex = simplex[rows[:, None], order]
        targets = targets[rows[:, None], order]
        count = keep.sum(1)
        direction[live] = projected[live]
        hit |= live & (_dot(direction, direction) <= (radius + tolerance)**2)
        live &= ~hit
    if radius:
        normal = _unit(direction)
    initial = time == 0
    normal[initial] = _unit(offset[initial])
    point = _witness(simplex, targets, count)
    point[initial] = _support(second[initial], normal[initial])
    return hit, time, point + target_radius * normal, normal


def run(query, data):
    query = resolve(query)
    first = query.shape.vertices @ data.rotation.swapaxes(-1, -2)
    best = np.full(data.nenv, 2., data.dtype)
    geom = np.full(data.nenv, -1, np.int32)
    point, normal = np.zeros_like(data.start), np.zeros_like(data.start)
    overlaps = np.full_like(data.overlaps, -1)
    for identity, target in query.targets:
        center = data.geom_xpos[:, identity]
        matrix = data.geom_xmat[:, identity]
        offset = data.start - center
        if target is None:
            result = _plane(first, query.shape.radius, offset, data.displacement, matrix[:, :, 2])
        else:
            radius = query.shape.radius + target.radius
            if len(query.shape.vertices) == len(target.vertices) == 1:
                result = _balls(offset, data.displacement, radius, target.radius)
            else:
                second = target.vertices @ matrix.swapaxes(-1, -2)
                result = _cast(first, second, offset, data.displacement, radius, target.radius)
        valid, time, witness, axis = result
        overlaps[valid & (time == 0), identity] = identity
        take = valid & (time < best)
        best[take], geom[take] = time[take], identity
        point[take], normal[take] = (center + witness)[take], axis[take]
    return data.replace(hit=geom >= 0, fraction=np.where(geom >= 0, best, -1), geom=geom, point=point,
                        normal=normal, overlaps=overlaps, count=(overlaps >= 0).sum(1, dtype=np.int32))
