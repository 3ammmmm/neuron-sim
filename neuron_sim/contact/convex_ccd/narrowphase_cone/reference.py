"""Meridian distances and finite face/edge witnesses in a cone-local frame."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.cone_geometry.static import BINDING, dispatch
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.types import GeomType

__all__ = ['BINDING', 'support', 'candidates', 'run']


def _dot(left, right):
    return np.sum(left * right, axis=-1)


def _div(num, den):
    return num / np.where(den != 0, den, 1)


def _radial(point):
    radial = point.copy()
    radial[..., 2] = 0
    length = np.sqrt(_dot(radial, radial))
    return length, _div(radial, length[..., None])


def support(direction, radius, height):
    """Canonical +Z support; ties choose the base, axial queries its center."""
    length, unit = _radial(direction)
    apex = direction[..., 2] * height > length * radius
    point = np.where(apex[..., None], 0, radius * unit)
    point[..., 2] = np.where(apex, height / 2, -height / 2)
    return point


def _point(cone, point, offset):
    radius, height = cone.radius, cone.height
    half = height / 2
    length, radial = _radial(point)
    radial[..., 0] += length == 0
    axial = point[..., 2]
    side = (height * length + radius * (axial - half)) / np.hypot(height, radius)
    base = -axial - half
    normal = radial * height
    normal[..., 2] = radius
    normal /= np.hypot(height, radius)
    normal = np.where((base > side)[..., None], np.array([0, 0, -1], point.dtype), normal)
    distance = np.maximum(base, side)
    apex = height * (axial - half) > radius * length
    rim = (length > radius) & (radius * (length - radius) > height * (axial + half))
    delta = point - np.where(apex[..., None], 0, radius * radial)
    delta[..., 2] -= np.where(apex, half, -half)
    norm = np.sqrt(_dot(delta, delta))
    normal = np.where((apex | rim)[..., None], _div(delta, norm[..., None]), normal)
    distance = np.where(apex | rim, norm, distance)
    return distance - offset, point - (.5 * (distance + offset))[..., None] * normal, normal


def _pick(records, index):
    return tuple(value[np.arange(len(index)), index] for value in records)


def _rim_parameter(radius, planar, foot, radial2, bottom, vertical):
    """Minimize squared distance to the base circle on the nearer half-line."""
    bias = (bottom + foot * vertical) * vertical
    speed2 = planar + vertical * vertical
    step = _div(np.abs(bias) + radius * np.sqrt(planar), speed2)
    for _ in range(5):
        square = radial2 + planar * step * step
        scale = _div(radius * planar, np.sqrt(square))
        derivative = speed2 - scale * _div(radial2, square)
        residual = (speed2 - scale) * step - np.abs(bias)
        step -= _div(residual, np.where(derivative > 0, derivative, 1))
    return foot + np.where(bias > 0, -step, step)


def _edges(cone, start, end, offset=0, valid=None):
    delta = end - start
    radius, height = cone.radius, cone.height
    planar = _dot(delta[..., :2], delta[..., :2])
    linear = _dot(start[..., :2], delta[..., :2])
    foot = -_div(linear, planar)
    nearest = start[..., :2] + foot[..., None] * delta[..., :2]
    slope = delta[..., 2] * (radius / height)
    denom = planar * (planar - slope * slope)
    radial2 = _dot(nearest, nearest)
    side = foot - slope * np.sqrt(_div(radial2, np.where(denom > 0, denom, 1)))
    apex = _div(delta[..., 2] * (height / 2) - _dot(start, delta), _dot(delta, delta))
    base = _div(-height / 2 - start[..., 2], delta[..., 2])
    bottom = start[..., 2] + height / 2
    rim = _rim_parameter(radius, planar, foot, radial2, bottom, delta[..., 2])
    bisector = (np.hypot(height, radius) + radius) / height
    intercept, rate = radius - bisector * bottom, bisector * delta[..., 2]
    quadratic = planar - rate * rate
    middle = linear + intercept * rate
    constant = _dot(start[..., :2], start[..., :2]) - intercept * intercept
    root = np.sqrt(np.maximum(middle * middle - quadratic * constant, 0))
    numerator = -middle + np.where(middle > 0, -root, root)
    params = (side, apex, base, foot, rim, _div(numerator, quadratic), _div(constant, numerator))
    points = [start, end] + [start + np.clip(param, 0, 1)[..., None] * delta for param in params]
    records = _point(cone, np.concatenate(points, axis=1), offset)
    if valid is not None:
        records[0][~np.tile(valid, (1, len(points)))] = CONTACT_INACTIVE_DIST
    return _pick(records, np.argmin(records[0], axis=1))


def _faces(cone, polygon, normal):
    point = support(-normal, cone.radius, cone.height)
    distance = _dot(normal, point - polygon[:, :, 0])
    sides = np.cross(np.roll(polygon, -1, axis=2) - polygon, normal[:, :, None])
    inside = np.all(_dot(sides, point[:, :, None] - polygon) <= 0, axis=2)
    return (distance, point - .5 * distance[..., None] * normal, -normal), inside


def _hfield(pair, relative, rotation, extent):
    field = pair.geometry
    size, data = field.hfield_size, field.hfield_data
    local = -np.vecmat(relative, rotation)
    dims = np.asarray(data.shape[::-1], relative.dtype) - 1
    low = np.maximum(0, np.floor((local[:, :2] - extent + size[:2]) * (.5 / size[:2]) * dims))
    high = np.minimum(dims, np.ceil((local[:, :2] + extent + size[:2]) * (.5 / size[:2]) * dims))
    offsets = np.indices((*pair.window, 2)).reshape(3, -1)
    row, col, tri = offsets
    left, bottom = low.astype(np.intp).T[:, :, None]
    left, bottom = left + col, bottom + row
    live = (left < high[:, 0, None]) & (bottom < high[:, 1, None])
    cols = np.stack((left, left + tri, left + 1), axis=-1)
    rows = np.stack((bottom + 1 - tri, bottom, bottom + 1), axis=-1)
    top = data[rows.clip(0, data.shape[0] - 1), cols.clip(0, data.shape[1] - 1)] * size[2]
    live &= (local[:, 2, None] - extent <= top.max(axis=-1)) & (local[:, 2, None] + extent >= -size[3])
    roof = np.stack((cols, rows, top), axis=-1).astype(relative.dtype)
    roof[..., :2] = roof[..., :2] * (2 * size[:2] / dims) - size[:2]
    polygon = relative[:, None, None] + np.matvec(rotation[:, None, None], roof)
    normal = _math.normalize(np.cross(polygon[:, :, 1] - polygon[:, :, 0], polygon[:, :, 2] - polygon[:, :, 0]))
    records, inside = _faces(pair.cone, polygon, normal)
    distance = np.where(live & inside, records[0], CONTACT_INACTIVE_DIST)
    face = _pick((distance, *records[1:]), np.argmin(distance, axis=1))
    start = np.concatenate(tuple(polygon[:, :, index] for index in (0, 1, 2)), axis=1)
    end = np.concatenate(tuple(polygon[:, :, index] for index in (1, 2, 0)), axis=1)
    edge = _edges(pair.cone, start, end, valid=np.tile(live, (1, 3)))
    better = edge[0] < face[0]
    return tuple(np.where(better if left.ndim == 1 else better[:, None], left, right)
                 for left, right in zip(edge, face, strict=True))


def _contact(model, pair, relative, rotation):
    cone, kind = pair.cone, pair.kind
    if kind == GeomType.PLANE:
        normal = rotation[..., 2]
        point = support(-normal, cone.radius, cone.height)
        distance = _dot(normal, point - relative)
        return distance, point - .5 * distance[:, None] * normal, -normal
    if kind == GeomType.SPHERE:
        return _point(cone, relative, model.geom_size[pair.other, 0])
    if kind == GeomType.CAPSULE:
        radius, half = model.geom_size[pair.other, :2]
        axis = rotation[..., 2] * half
        return _edges(cone, (relative - axis)[:, None], (relative + axis)[:, None], radius)
    if kind == GeomType.HFIELD:
        params = make_contact_params(model)
        slot = pair.slots.start
        return _hfield(pair, relative, rotation, pair.bound + params.margin[slot] + params.gap[slot])
    hull = pair.geometry
    vertices = np.matvec(rotation[:, None], hull.vert) + relative[:, None]
    faces, inside = _faces(cone, vertices[:, hull.face], np.matvec(rotation[:, None], hull.face_normal))
    index = np.argmax(faces[0], axis=1)
    face = _pick(faces, index)
    valid = inside[np.arange(len(index)), index]
    edge = _edges(cone, vertices[:, hull.edge[:, 0]], vertices[:, hull.edge[:, 1]])
    return tuple(np.where(valid if left.ndim == 1 else valid[:, None], left, right)
                 for left, right in zip(face, edge, strict=True))


def candidates(model, data):
    model = model.cast(data.dtype)
    dist, pos, frame = data.cand_dist.copy(), data.cand_pos.copy(), data.cand_frame.copy()
    for pair in dispatch(model)[1]:
        geom, other = pair.cone.geom, pair.other
        axis = abs(pair.cone.axis) - 1
        basis = np.roll(data.geom_xmat[:, geom], 2 - axis, axis=-1)
        if pair.cone.axis < 0:
            basis[..., 1:] *= -1
        center = data.geom_xpos[:, geom]
        relative = np.vecmat(data.geom_xpos[:, other] - center, basis)
        rotation = basis.swapaxes(1, 2) @ data.geom_xmat[:, other]
        gap, point, normal = _contact(model, pair, relative, rotation)
        slot = pair.slots.start
        dist[:, pair.slots], pos[:, pair.slots], frame[:, pair.slots] = CONTACT_INACTIVE_DIST, 0, 0
        dist[:, slot] = gap
        valid = gap < CONTACT_INACTIVE_DIST
        pos[valid, slot] = (center + np.matvec(basis, point))[valid]
        frame[valid, slot] = _math.make_frame(pair.sign * np.matvec(basis, normal))[valid]
    return data.replace(cand_dist=dist, cand_pos=pos, cand_frame=frame)


run = candidates
