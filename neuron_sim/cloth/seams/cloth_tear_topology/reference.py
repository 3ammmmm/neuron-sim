"""Irreversible cuts in oriented triangle cloth."""

from typing import NamedTuple

import numpy as np


class ClothTopology(NamedTuple):
    edges: np.ndarray
    sides: np.ndarray
    reference_area: np.ndarray
    count: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    mass: np.ndarray
    fixed: np.ndarray
    faces: np.ndarray
    plastic_stretch: np.ndarray
    boundary: np.ndarray
    hinges: np.ndarray
    active: np.ndarray
    rest_angle: np.ndarray
    seam_active: np.ndarray


def _pairs(faces):
    incidence = {}
    for face, tri in enumerate(faces):
        if len(set(tri)) != 3:
            raise ValueError('repeated vertex in triangle')
        for corner, start in enumerate(tri):
            end = tri[(corner + 1) % 3]
            key = tuple(sorted((start, end)))
            incidence.setdefault(key, []).append((face, corner))
    edges, sides = [], []
    for edge, pair in sorted(incidence.items()):
        if len(pair) == 1:
            continue
        if len(pair) != 2 or faces[pair[0]] == faces[pair[1]]:
            raise ValueError('expected consistently oriented manifold edges')
        edges.append(edge)
        sides.append(pair)
    return np.array(edges, int).reshape(-1, 2), np.array(sides, int).reshape(-1, 2, 2)


def _splits(faces, sides):
    incident = {}
    links = [[] for _ in range(faces.size)]
    for corner, node in enumerate(faces.flat):
        incident.setdefault(node, []).append(corner)
    for (left, first), (right, second) in sides:
        for offset in (0, 1):
            start = 3 * left + (first + offset) % 3
            end = 3 * right + (second + 1 - offset) % 3
            links[start].append(end)
            links[end].append(start)
    for node, corners in incident.items():
        unseen = set(corners)
        groups = []
        for root in corners:
            if root not in unseen:
                continue
            unseen.remove(root)
            group = [root]
            for corner in group:
                for neighbor in links[corner]:
                    if neighbor in unseen:
                        unseen.remove(neighbor)
                        group.append(neighbor)
            groups.append(np.array(group))
        if len(groups) > 1:
            yield node, groups


def _hinges(faces, sides):
    (left, first), (right, second) = sides.transpose(1, 2, 0)
    return np.column_stack((faces[left, first], faces[left, (first + 1) % 3],
                            faces[left, (first + 2) % 3], faces[right, (second + 2) % 3]))


def _mask(value, shape):
    result = np.broadcast_to(value, shape)
    if result.dtype != np.bool_:
        raise TypeError('expected boolean mask')
    return result


def initialize(position, velocity, faces, reference_area, mass, capacity, *, fixed=False,
               plastic_stretch=1., rest_angle=0., seam_active=()):
    """Pad (E,V,3) states to capacity and pair static (F,3) oriented faces.

    Edges are lexicographically sorted original interior endpoint pairs.
    sides[h] holds two (face, local start corner) records in face order.
    Area, mass, fixed, stretch and rest angle broadcast to (E,F), (E,V),
    (E,V), (E,F,2) and (E,H); seam flags have shape (S,) or (E,S).
    """
    dtype = position.dtype
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching (env, vertex, 3) states')
    if dtype not in (np.float32, np.float64) or velocity.dtype != dtype:
        raise TypeError('expected matching float32 or float64 states')
    envs, vertices = position.shape[:2]
    faces = np.asarray(faces)
    if capacity < vertices or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('invalid capacity or triangle array')
    if np.any((faces < 0) | (faces >= vertices)):
        raise IndexError('face vertex out of range')
    faces = faces.astype(int)
    edges, sides = _pairs(faces)
    if next(_splits(faces, sides), None) is not None:
        raise ValueError('disconnected initial vertex fan')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), shape).copy()

    def pad(array):
        result = np.zeros((envs, capacity, *array.shape[2:]), array.dtype)
        result[:, :vertices] = array
        return result

    area = field(reference_area, (envs, len(faces)))
    mass = field(mass, (envs, vertices))
    if not np.all(np.isfinite(area) & (area > 0)) or not np.all(np.isfinite(mass) & (mass >= 0)):
        raise ValueError('expected positive reference areas and nonnegative masses')
    boundary = np.ones(faces.shape, bool)
    boundary[sides[..., 0], sides[..., 1]] = False
    active = np.ones((envs, len(edges)), bool)
    seams = np.asarray(seam_active)
    if seams.ndim not in (1, 2):
        raise ValueError('expected seam flags (S,) or (E,S)')
    seams = _mask(seams, (envs, seams.shape[-1])).copy() if seams.size else np.zeros((envs, 0), bool)
    return ClothTopology(edges, sides, area, np.full(envs, vertices), pad(position), pad(velocity), pad(mass),
                         pad(_mask(fixed, mass.shape)), np.tile(faces, (envs, 1, 1)),
                         field(plastic_stretch, (*area.shape, 2)), np.tile(boundary, (envs, 1, 1)),
                         np.tile(_hinges(faces, sides), (envs, 1, 1)), active, field(rest_angle, active.shape), seams)


def cloth_tear_topology(state, release=False, seam_release=False):
    """Return (new state, accepted[E]); input arrays are never modified.

    Boolean events broadcast to (E,H) and (E,S) in stable slot order.
    Each cut exposes both directed sides, even with two connected tips.
    The lowest face of each old fan keeps its node. Other components take
    appended slots and inherit velocity, position and prescribed status.
    An overflow rejects the entire environment, including seam changes.
    """
    cuts = _mask(release, state.active.shape) & state.active
    seams = _mask(seam_release, state.seam_active.shape)
    result = ClothTopology(*(array.copy() for array in state))
    accepted = np.ones(len(state.count), bool)
    for env in range(len(accepted)):
        if cuts[env].any():
            live = state.active[env] & ~cuts[env]
            faces = result.faces[env]
            splits = list(_splits(faces, state.sides[live]))
            required = sum(len(groups) - 1 for _, groups in splits)
            if state.count[env] + required > state.mass.shape[1]:
                accepted[env] = False
                continue
            for node, groups in splits:
                weights = np.array([state.reference_area[env, group // 3].sum() for group in groups])
                shares = weights / weights.sum()
                for index, group in enumerate(groups):
                    target = node
                    if index:
                        target = result.count[env]
                        result.count[env] += 1
                        result.position[env, target] = state.position[env, node]
                        result.velocity[env, target] = state.velocity[env, node]
                        result.fixed[env, target] = state.fixed[env, node]
                        faces.flat[group] = target
                    result.mass[env, target] = state.mass[env, node] * shares[index]
            exposed = state.sides[cuts[env]]
            result.boundary[env, exposed[..., 0], exposed[..., 1]] = True
            result.active[env] = live
            result.hinges[env, live] = _hinges(faces, state.sides[live])
            result.hinges[env, ~live] = 0
            result.rest_angle[env, ~live] = 0
        result.seam_active[env, seams[env]] = False
    return result, accepted
