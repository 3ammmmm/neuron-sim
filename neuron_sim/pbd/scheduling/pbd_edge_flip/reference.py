"""Oriented surface edge flips followed by a compliant distance sweep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import DynamicTopologyStep, pbd_dynamic_topology


class EdgeFlipStep(NamedTuple):
    triangles: np.ndarray
    accepted: np.ndarray
    face_edges: np.ndarray
    neighbors: np.ndarray
    rest_length: np.ndarray
    step: DynamicTopologyStep


def _incidence(faces, enabled):
    incidence = {}
    for face in np.flatnonzero(enabled):
        nodes = faces[face].tolist()
        for side, start in enumerate(nodes):
            end = nodes[(side + 1) % 3]
            key = min(start, end), max(start, end)
            incidence.setdefault(key, []).append((face, side, start, nodes[side - 1]))
    return incidence


def _oriented(points, patch):
    start, second, third = points[patch].transpose(1, 0, 2)
    normals = np.cross(second - start, third - start)
    direction = normals[0] + normals[1]
    return np.all(normals @ direction > 0)


def _flip(faces, enabled, requests, position, material):
    incidence = _incidence(faces, enabled)
    occupied = set(incidence)
    locked = set()
    accepted = np.zeros(len(requests), dtype=bool)
    for slot, pair in enumerate(requests.tolist()):
        start, end = sorted(pair)
        sides = incidence.get((start, end), ())
        if len(sides) != 2:
            continue
        first, second = sorted(sides, key=lambda side: side[2])
        left, _, forward, tip = first
        right, _, backward, other = second
        diagonal = min(tip, other), max(tip, other)
        if (forward == backward or left in locked or right in locked or diagonal in occupied
                or len({start, end, tip, other}) != 4):
            continue
        patch = [[start, end, tip], [end, start, other], [tip, other, end], [other, tip, start]]
        if not (_oriented(position, patch) and _oriented(material, patch)):
            continue
        faces[[left, right]] = patch[2:]
        occupied.add(diagonal)
        locked.update((left, right))
        accepted[slot] = True
    return accepted, occupied - incidence.keys()


def pbd_edge_flip(timestep, position, velocity, acceleration, inv_mass, material, compliance,
                  triangles, requests, valid, face_valid, previous=None) -> EdgeFlipStep:
    """Flip (E,R,2) unordered requests on (E,F,3) oriented triangles.

    In request order, reserve both original faces and the new diagonal on
    success. Both embeddings must keep all four projected areas positive
    along their respective old area sums. Missing edges (including -1)
    are no-ops. Environments without a success do not advance.

    Material coordinates match position (E,P,3); compliance is scalar.
    Pass step.history from the previous call with the same particle slots.
    Edges sort by min*P+max, padded to 3F. Side j runs from j to j+1;
    neighbors are -1 at boundaries/inactive faces and -2 for >2 uses.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or material.shape != position.shape:
        raise ValueError('expected matching (E,P,3) position and material coordinates')
    batch, particles = position.shape[:2]
    if material.dtype != position.dtype:
        raise TypeError('material must match particle precision')
    for indices, width in ((triangles, 3), (requests, 2)):
        if (indices.ndim != 3 or indices.shape[0] != batch or indices.shape[2] != width
                or indices.dtype.kind not in 'iu'):
            raise ValueError('expected batched integer faces and requests')
    if (face_valid.shape != triangles.shape[:2] or face_valid.dtype != np.bool_
            or valid.shape != position.shape[:2] or valid.dtype != np.bool_ or inv_mass.shape != valid.shape):
        raise ValueError('expected per-face and per-particle masks and inverse masses')
    if np.any(valid & ~(inv_mass >= 0)):
        raise ValueError('negative or invalid inverse mass')
    rows, slots = np.nonzero(face_valid)
    nodes = triangles[rows, slots]
    if np.any(nodes < 0) or np.any(nodes >= particles):
        raise ValueError('face index out of range')
    enabled = face_valid.copy()
    enabled[rows, slots] = valid[rows[:, None], nodes].all(axis=1)
    softness = np.asarray(compliance, dtype=position.dtype)
    if softness.ndim or not np.isfinite(softness) or softness < 0:
        raise ValueError('expected finite nonnegative scalar compliance')

    faces = triangles.copy()
    accepted = np.zeros(requests.shape[:2], dtype=bool)
    face_edges = np.full(faces.shape, -1, dtype=np.intp)
    neighbors = np.full_like(face_edges, -1)
    ids = np.full((batch, 3 * faces.shape[1]), -1, dtype=np.int64)
    pairs = np.full(ids.shape + (2,), -1, dtype=np.intp)
    if previous is not None and (previous.edge_id.ndim != 2 or len(previous.edge_id) != batch):
        raise ValueError('incompatible edge history')
    old_ids = None if previous is None else previous.edge_id.copy()
    for env in range(batch):
        accepted[env], added = _flip(faces[env], enabled[env], requests[env], position[env], material[env])
        incidence = _incidence(faces[env], enabled[env])
        for edge, (pair, sides) in enumerate(sorted(incidence.items())):
            pairs[env, edge] = pair
            ids[env, edge] = pair[0] * particles + pair[1]
            if old_ids is not None and pair in added:
                old_ids[env, old_ids[env] == ids[env, edge]] = -1
            for index, (face, side, _, _) in enumerate(sides):
                face_edges[env, face, side] = edge
                if len(sides) > 1:
                    neighbors[env, face, side] = sides[1 - index][0] if len(sides) == 2 else -2

    rest = np.zeros(ids.shape, dtype=position.dtype)
    rows, slots = np.nonzero(ids >= 0)
    left, right = pairs[rows, slots].T
    rest[rows, slots] = np.hypot.reduce(material[rows, left] - material[rows, right], axis=1)
    idle = ~accepted.any(axis=1)
    weights = np.where(idle[:, None], 0, inv_mass)
    history = None if previous is None else previous._replace(edge_id=old_ids)
    step = pbd_dynamic_topology(timestep, position, velocity, acceleration, weights, rest,
                                np.full_like(rest, softness), pairs, ids, valid, ids >= 0, 1, history)
    step.predicted_position[idle] = position[idle]
    step.position[idle] = position[idle]
    step.velocity[idle] = velocity[idle]
    return EdgeFlipStep(faces, accepted, face_edges, neighbors, rest, step)
