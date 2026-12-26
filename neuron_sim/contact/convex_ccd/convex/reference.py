# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/collision_convex.py (MuJoCo 4.1.0).
# Changes: batched NumPy, masked faces.
"""Fixed-shape convex face operations. Leading axes broadcast; xyz is last."""

import numpy as np

from neuron_sim.contact.convex_ccd.convex.static import PREVIOUS_OR_SELF


def _dot(first, second):
    return np.sum(first * second, axis=-1)


def _nonzero(value):
    return np.where(value == 0, value.dtype.type(1e-6), value)


def _points(poly, indices):
    return np.take_along_axis(poly, indices[..., None], axis=-2)


def manifold_points(poly, mask, normal):
    """Return four indices in MJX selection order (ties use the first index)."""
    batch = np.broadcast_shapes(poly.shape[:-2], mask.shape[:-1], normal.shape[:-1])
    poly = np.broadcast_to(poly, batch + poly.shape[-2:])
    mask = np.broadcast_to(mask, poly.shape[:-1])
    penalty = np.where(mask, poly.dtype.type(0), poly.dtype.type(-1e6))
    first = np.argmax(penalty, axis=-1, keepdims=True)
    anchor = _points(poly, first)
    poly = np.where(mask[..., None], poly, anchor)
    delta = anchor - poly
    second = np.argmax(_dot(delta, delta) + penalty, axis=-1, keepdims=True)
    far = _points(poly, second)
    normal = normal[..., None, :]
    width = np.abs(_dot(delta, np.cross(normal, anchor - far)))
    third = np.argmax(width + penalty, axis=-1, keepdims=True)
    apex = _points(poly, third)
    side1 = np.abs(_dot(delta, np.cross(normal, anchor - apex))) + penalty
    side2 = np.abs(_dot(far - poly, np.cross(normal, far - apex))) + penalty
    fourth = np.argmax(np.where(mask, side1 + side2, -np.inf), axis=-1, keepdims=True)
    return np.concatenate((first, second, third, fourth), axis=-1)


def closest_segment_point_plane(a, b, p0, plane_normal):
    direction = b - a
    param = (_dot(p0, plane_normal) - _dot(a, plane_normal)) / _nonzero(_dot(direction, plane_normal))
    return a + np.clip(param, 0, 1)[..., None] * direction


def project_pt_onto_plane(pt, plane_pt, plane_normal):
    """Orthogonally project a point using a unit normal."""
    return pt - _dot(pt - plane_pt, plane_normal)[..., None] * plane_normal


def project_poly_onto_plane(poly, plane_pt, plane_normal):
    unit = plane_normal / _nonzero(np.linalg.norm(plane_normal, axis=-1, keepdims=True))
    return project_pt_onto_plane(poly, plane_pt[..., None, :], unit[..., None, :])


def project_poly_onto_poly_plane(poly1, norm1, poly2, norm2):
    height = _dot(poly2[..., 0, :], norm2)[..., None] - _dot(poly1, norm2[..., None, :])
    param = height / _nonzero(_dot(norm1, norm2))[..., None]
    return poly1 + param[..., None] * norm1[..., None, :]


def point_in_front_of_plane(plane_pt, plane_normal, pt):
    return _dot(pt - plane_pt, plane_normal) > 1e-6


def clip_edge_to_planes(p0, p1, plane_pts, plane_normals):
    """Return (..., 2, 3) endpoints and one validity bit per edge."""
    start, end = p0[..., None, :], p1[..., None, :]
    outside0 = point_in_front_of_plane(plane_pts, plane_normals, start)
    outside1 = point_in_front_of_plane(plane_pts, plane_normals, end)
    hits = closest_segment_point_plane(start, end, plane_pts, plane_normals)

    def endpoint(origin, other, outside):
        candidates = np.where(outside[..., None], hits, origin)
        distance = _dot(candidates - origin, other - origin)
        return _points(candidates, np.argmax(distance, axis=-1, keepdims=True))[..., 0, :]

    valid = ~np.any(outside0 & outside1, axis=-1)
    first = np.where(valid[..., None], endpoint(start, end, outside0), p0)
    last = np.where(valid[..., None], endpoint(end, start, outside1), p1)
    return np.stack((first, last), axis=-2), valid & (_dot(last - first, p1 - p0) >= 0)


def _edges(poly, normal, mask):
    if mask is None:
        mask = np.ones(poly.shape[:-1], dtype=bool)
    else:
        mask = np.broadcast_to(mask, poly.shape[:-1])
    poly = np.where(mask[..., None], poly, 0)
    last = np.maximum(mask.sum(axis=-1, keepdims=True) - 1, 0)
    start = np.concatenate((_points(poly, last), poly[..., :-1, :]), axis=-2)
    normals = np.cross(poly - start, normal[..., None, :])
    return start, poly, np.where(mask[..., None], normals, 0), mask


def clip(clipping_poly, subject_poly, clipping_normal, subject_normal, clipping_mask=None, subject_mask=None):
    """Clip CCW faces. Optional vertex masks are valid prefixes (arange < face_nvert)."""
    batch = np.broadcast_shapes(clipping_poly.shape[:-2], subject_poly.shape[:-2],
                                clipping_normal.shape[:-1], subject_normal.shape[:-1],
                                np.shape(clipping_mask)[:-1], np.shape(subject_mask)[:-1])
    clipping_poly = np.broadcast_to(clipping_poly, batch + clipping_poly.shape[-2:])
    subject_poly = np.broadcast_to(subject_poly, batch + subject_poly.shape[-2:])
    ref0, ref1, ref_planes, ref_mask = _edges(clipping_poly, clipping_normal, clipping_mask)
    sub0, sub1, sub_planes, sub_mask = _edges(subject_poly, subject_normal, subject_mask)

    def against(start, end, mask, plane_pts, planes, plane_mask):
        points, valid = clip_edge_to_planes(start, end, plane_pts[..., None, :, :], planes[..., None, :, :])
        valid = valid & mask & np.any(plane_mask, axis=-1, keepdims=True)
        return points.reshape(points.shape[:-3] + (-1, 3)), np.repeat(valid, 2, axis=-1)

    incident, incident_mask = against(sub0, sub1, sub_mask, ref0, ref_planes, ref_mask)
    proj0 = project_poly_onto_poly_plane(ref0, clipping_normal, sub1, subject_normal)
    proj1 = project_poly_onto_poly_plane(ref1, clipping_normal, sub1, subject_normal)
    reference, reference_mask = against(proj0, proj1, ref_mask, sub0, sub_planes, sub_mask)
    return np.concatenate((incident, reference), axis=-2), np.concatenate((incident_mask, reference_mask), axis=-1)


def create_contact_manifold(clipping_poly, subject_poly, clipping_norm, subject_norm, sep_axis,
                            clipping_mask=None, subject_mask=None):
    """Return signed depths (1 for unused slots), reference points and -sep_axis."""
    incident, mask = clip(clipping_poly, subject_poly, clipping_norm, subject_norm, clipping_mask, subject_mask)
    origin = clipping_poly[..., 0, :]
    reference = project_poly_onto_plane(incident, origin, clipping_norm)
    mask &= point_in_front_of_plane(origin[..., None, :], -clipping_norm[..., None, :], incident)
    best = manifold_points(reference, mask, clipping_norm)
    pos = _points(reference, best)
    unique = np.sum((best[..., :, None] == best[..., None, :]) & PREVIOUS_OR_SELF, axis=-1) == 1
    active = np.take_along_axis(mask, best, axis=-1) & unique
    depth = _dot(_points(incident, best) - pos, clipping_norm[..., None, :])
    dist = np.where(active, depth, 1)
    normal = np.broadcast_arrays(-sep_axis[..., None, :], pos)[0]
    return np.broadcast_to(dist, normal.shape[:-1]), np.broadcast_to(pos, normal.shape), normal
