"""One frame of mixed rigid-body PGS with island-independent history."""

from typing import NamedTuple

import numpy as np

from neuron_sim.solver.pgs.pgs_island_step.reference import _partition

EQUALITY, LIMIT, CONTACT = range(3)


class IslandHistory(NamedTuple):
    row_id: np.ndarray
    kind: np.ndarray
    body_id: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray


class IslandTransfer(NamedTuple):
    body_island: np.ndarray
    row_island: np.ndarray
    source: np.ndarray
    warmstart: np.ndarray
    cvel: np.ndarray
    history: IslandHistory


def _project(value, friction):
    value[0] = max(value[0], 0)
    radius = friction * value[0]
    length = np.hypot(value[1], value[2])
    if length > radius:
        value[1:] *= radius / length
    return value


def _key(state, env, row):
    return state.kind[env, row], state.row_id[env, row], *state.body_id[env, row]


def pgs_island_transfer(cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active,
                        row_id, kind, frame, friction, iterations, history=None):
    """Solve one frame from free world COM cvel (E,B,6), angular first.

    Pass the previous result's history only. Stable integer row_id, kind
    (EQUALITY, LIMIT or CONTACT), mask and nonnegative friction are (E,R).
    Match the first responsive occurrence of each (kind, id, ordered body
    pair) once per environment. Slot count and order may change each frame.
    body_id (E,R,2) indexes distinct endpoints; inv_mass (E,B) and world
    inv_inertia (E,B,3,3) both vanish for prescribed bodies.

    Signed efc_J (E,R,3,2,6) and additive bias (E,R,3) use axis zero
    alone for scalar equalities and nonnegative limits. Contact axes are
    normal then two tangents, with orthonormal world frame (E,R,3,3)
    stored by row. Floats share precision. All active edges determine
    topology; only blocks with positive response on every used axis solve.
    Apply migrated impulses once, then scan in current slot order per island.
    Labels are minimum dynamic body indices (-1 if unowned); source is
    the previous slot or -1. History contains only this frame's solution.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    dynamic = (inv_mass != 0) | inv_inertia.any(axis=(-2, -1))
    body_island = np.full(dynamic.shape, -1, dtype=np.intp)
    row_island = np.full(efc_active.shape, -1, dtype=np.intp)
    source = np.full_like(row_island, -1)
    warm = np.zeros_like(bias)
    velocity = cvel.copy()
    current = IslandHistory(row_id.copy(), kind.copy(), body_id.copy(), np.zeros_like(efc_active),
                            frame.copy(), np.zeros_like(bias))
    for env in range(len(cvel)):
        rows = np.flatnonzero(efc_active[env])
        ends = body_id[env, rows]
        if np.any((ends < 0) | (ends >= cvel.shape[1])) or np.any(ends[:, 0] == ends[:, 1]):
            raise ValueError('active rows require distinct in-range endpoints')
        if not np.isin(kind[env, rows], (EQUALITY, LIMIT, CONTACT)).all():
            raise ValueError('unknown row kind')
        groups = _partition(dynamic[env], ends, rows, body_island[env], row_island[env])
        available = {}
        if history is not None:
            for old in np.flatnonzero(history.valid[env]):
                if np.isfinite(history.impulse[env, old]).all():
                    available.setdefault(_key(history, env, old), old)

        for group in groups:
            blocks = []
            for local in group:
                row = rows[local]
                pair = ends[local]
                family = kind[env, row]
                width = 3 if family == CONTACT else 1
                jac = efc_J[env, row, :width]
                response = np.empty_like(jac)
                response[..., :3] = np.einsum('sij,asj->asi', inv_inertia[env, pair], jac[..., :3])
                response[..., 3:] = inv_mass[env, pair, None] * jac[..., 3:]
                diagonal = np.sum(jac * response, axis=(1, 2))
                if not (diagonal > 0).all():
                    continue
                current.valid[env, row] = True
                force = current.impulse[env, row, :width]
                old = available.pop(_key(current, env, row), -1)
                if old >= 0:
                    source[env, row] = old
                    previous = history.impulse[env, old]
                    if family == CONTACT:
                        world = previous @ history.frame[env, old]
                        force[:] = _project(frame[env, row] @ world, friction[env, row])
                    else:
                        force[0] = previous[0] if family == EQUALITY else max(previous[0], 0)
                    warm[env, row, :width] = force
                    velocity[env, pair] += np.einsum('a,asj->sj', force, response)
                blocks.append((row, pair, family, jac, response, diagonal, force))

            for _ in range(iterations):
                for row, pair, family, jac, response, diagonal, force in blocks:
                    speed = np.sum(jac[0] * velocity[env, pair]) + bias[env, row, 0]
                    normal = force[0] - speed / diagonal[0]
                    if family != EQUALITY:
                        normal = max(normal, 0)
                    velocity[env, pair] += (normal - force[0]) * response[0]
                    force[0] = normal
                    if family == CONTACT:
                        speed = np.sum(jac[1:] * velocity[env, pair], axis=(1, 2)) + bias[env, row, 1:]
                        previous = force[1:].copy()
                        force[1:] -= speed / diagonal[1:]
                        _project(force, friction[env, row])
                        velocity[env, pair] += np.einsum('a,asj->sj', force[1:] - previous, response[1:])
    velocity[~dynamic] = cvel[~dynamic]
    return IslandTransfer(body_island, row_island, source, warm, velocity, current)
