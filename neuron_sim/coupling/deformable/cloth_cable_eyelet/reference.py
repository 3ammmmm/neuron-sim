"""Sliding material contacts on one ordered cable threaded through cloth."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class EyeletSide(NamedTuple):
    point_position: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


class ClothCableEyelet(NamedTuple):
    coordinate: np.ndarray
    slip: np.ndarray
    segment: np.ndarray
    fraction: np.ndarray
    side_length: np.ndarray
    available: np.ndarray
    tension: np.ndarray
    cloth: EyeletSide
    cable: EyeletSide


def _slide(length, initial, total, limit, iterations):
    boundaries = np.empty((len(length), length.shape[1] + 1), dtype=length.dtype)
    boundaries[:, 0], boundaries[:, -1] = 0, total
    current = boundaries[:, 1:-1]
    current[:] = initial
    lower, upper = initial - limit, initial + limit
    for _ in range(iterations):
        for ring in range(initial.shape[1]):
            left, right = boundaries[:, ring], boundaries[:, ring + 2]
            left_taut = left + length[:, ring]
            right_taut = right - length[:, ring + 1]
            target = np.where(left_taut > right_taut, (left_taut + right_taut) / 2,
                              np.clip(initial[:, ring], left_taut, right_taut))
            current[:, ring] = np.clip(target, np.maximum(left, lower[:, ring]),
                                       np.minimum(right, upper[:, ring]))
        if initial.shape[1] <= 1:
            break
    return current, np.diff(boundaries, axis=1)


def cloth_cable_eyelet(cloth_position, cable_position, faces, weights, rest_length, coordinate,
                       stiffness, *, max_slip=np.inf, cloth_fixed=False, cable_fixed=False,
                       iterations=32) -> ClothCableEyelet:
    """Evaluate one frame of coupling loads, without mesh internal forces or integration.

    Positions are (env, node, 3). Cable nodes are in material order, with
    shared positive rest_length per edge. Faces (ring, 3) are in threading
    order; weights broadcast to (env, ring, 3). Pass the returned coordinate
    (absolute rest arc from node zero) into the next frame. max_slip is a
    per-frame distance, zero locks, infinity frees; both broadcast to (env, ring).

    Straight spans join the cable ends via the cloth points. Each span has
    tension stiffness * max(length - available, 0), with common stiffness
    scalar or (env, 1). Each sweep minimizes the adjacent spring energy in
    turn, projecting onto ordered travel bounds and preferring the original
    coordinate on a slack plateau. Multiple rings approximate equilibrium
    after the requested sweeps. Side fields are (env, ring, left/right).

    Only the eyelet exchange is assembled: the cable receives the opposite
    point load at the updated material interpolation, not at the span ends.
    Interior knots belong to the following edge. Fixed masks broadcast to
    (env, node); reaction balances the assembled load on fixed nodes only.
    """
    dtype = cloth_position.dtype
    for position in (cloth_position, cable_position):
        if position.ndim != 3 or position.shape[-1] != 3 or len(position) != len(cloth_position):
            raise ValueError('expected matching (env, node, 3) positions')
        if dtype not in (np.float32, np.float64) or position.dtype != dtype:
            raise TypeError('positions must share a float32 or float64 dtype')
        if not np.isfinite(position).all():
            raise ValueError('expected finite positions')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer (ring, 3) faces')
    if (np.any(faces < 0) or np.any(faces >= cloth_position.shape[1])
            or np.any(np.diff(np.sort(faces), axis=1) == 0)):
        raise ValueError('invalid cloth triangle')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError('expected a positive sweep count')
    rest = np.asarray(rest_length, dtype=dtype)
    if rest.shape != (cable_position.shape[1] - 1,) or not rest.size:
        raise ValueError('expected one rest length per cable edge')
    knots = np.concatenate((np.zeros(1, dtype=dtype), np.cumsum(rest)))
    if not np.all(np.isfinite(knots)) or np.any(np.diff(knots) <= 0):
        raise ValueError('material knots must be finite and strictly increasing')
    shape = (len(cloth_position), len(faces))
    bary = np.broadcast_to(np.asarray(weights, dtype=dtype), (*shape, 3))
    if not np.all((bary >= 0) & (bary <= 1)) or np.any(abs(bary.sum(-1) - 1) > 3 * np.finfo(dtype).eps):
        raise ValueError('expected barycentric weights')
    initial = np.broadcast_to(np.asarray(coordinate, dtype=dtype), shape)
    limit = np.broadcast_to(np.asarray(max_slip, dtype=dtype), shape)
    spring = np.broadcast_to(np.asarray(stiffness, dtype=dtype), (shape[0], 1))
    if not np.all((initial >= 0) & (initial <= knots[-1])) or np.any(np.diff(initial, axis=1) < 0):
        raise ValueError('expected ordered material coordinates on cable')
    if not np.all(limit >= 0) or not np.all(np.isfinite(spring) & (spring >= 0)):
        raise ValueError('invalid travel limit or stiffness')

    point = (cloth_position[:, faces] * bary[..., None]).sum(axis=2)
    path = np.concatenate((cable_position[:, :1], point, cable_position[:, -1:]), axis=1)
    length, tangent = _normalize(np.diff(path, axis=1))
    updated, available = _slide(length, initial, knots[-1], np.where(spring > 0, limit, 0), iterations)
    tension = spring * np.maximum(length - available, 0)
    pull = tension[..., None] * tangent
    force = np.diff(pull, axis=1)

    segment = np.searchsorted(knots[1:-1], updated, side='right')
    fraction = (updated - knots[segment]) / (knots[segment + 1] - knots[segment])
    edges = np.stack((segment, segment + 1), axis=-1)
    basis = np.stack((1 - fraction, fraction), axis=-1)
    env = np.arange(shape[0])[:, None, None]
    contact = (cable_position[env, edges] * basis[..., None]).sum(axis=2)

    def assemble(position, nodes, interpolation, site, load, fixed):
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed masks')
        total = np.zeros_like(position)
        np.add.at(total, (env, nodes), interpolation[..., None] * load[:, :, None])
        return EyeletSide(site, load, total, np.where(fixed[..., None], -total, 0))

    def sides(values):
        return np.stack((values[:, :-1], values[:, 1:]), axis=-1)

    return ClothCableEyelet(updated, updated - initial, segment, fraction, sides(length), sides(available),
                            sides(tension), assemble(cloth_position, faces, bary, point, force, cloth_fixed),
                            assemble(cable_position, edges, basis, contact, -force, cable_fixed))
