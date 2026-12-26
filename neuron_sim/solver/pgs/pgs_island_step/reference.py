"""Fixed-budget scalar PGS on dynamic rigid-body islands."""

from typing import NamedTuple

import numpy as np


class IslandStep(NamedTuple):
    body_island: np.ndarray
    row_island: np.ndarray
    impulse: np.ndarray
    delta: np.ndarray
    cvel: np.ndarray


def _partition(dynamic, ends, rows, body_island, row_island):
    neighbors = [[] for _ in dynamic]
    for first, second in ends:
        if dynamic[first] and dynamic[second]:
            neighbors[first].append(second)
            neighbors[second].append(first)

    groups = {}
    for root in np.flatnonzero(dynamic):
        if body_island[root] >= 0:
            continue
        body_island[root] = root
        groups[root] = []
        stack = [root]
        while stack:
            for other in neighbors[stack.pop()]:
                if body_island[other] < 0:
                    body_island[other] = root
                    stack.append(other)

    for local, (first, second) in enumerate(ends):
        owner = max(body_island[first], body_island[second])
        if owner >= 0:
            row_island[rows[local]] = owner
            groups[owner].append(local)
    return groups.values()


def pgs_island_step(cvel, inv_mass, inv_inertia, body_id, efc_J, bias, efc_active, unilateral, iterations):
    """Solve J cvel + bias = 0 (>= 0 for unilateral rows), starting at zero impulse.

    World COM cvel (E,B,6) is angular then linear. Zero inverse mass (E,B)
    AND zero world inverse inertia (E,B,3,3) prescribe a body's velocity.
    Active rows have distinct body_id endpoints (E,R,2) and signed spatial
    covectors efc_J (E,R,2,6). Bias and both masks are (E,R). All floating
    arrays share float32 or float64 precision.

    The least dynamic body index labels each island, including singletons.
    Fixed bodies, disabled rows and fixed-only rows have label -1. Scan
    islands by label and their rows by input slot. Zero-response rows keep
    their topology but apply nothing. Return body and row labels, accumulated
    impulse (E,R), applied changes (E,iterations,R) and final body cvel.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    dynamic = (inv_mass != 0) | inv_inertia.any(axis=(-2, -1))
    body_island = np.full(dynamic.shape, -1, dtype=np.intp)
    row_island = np.full(efc_active.shape, -1, dtype=np.intp)
    impulse = np.zeros_like(bias)
    delta = np.zeros((len(cvel), iterations, bias.shape[1]), dtype=cvel.dtype)
    velocity = cvel.copy()
    for env in range(len(cvel)):
        rows = np.flatnonzero(efc_active[env])
        ends = body_id[env, rows]
        if np.any((ends < 0) | (ends >= cvel.shape[1])) or np.any(ends[:, 0] == ends[:, 1]):
            raise ValueError('active rows require distinct in-range endpoints')
        groups = _partition(dynamic[env], ends, rows, body_island[env], row_island[env])
        jac = efc_J[env, rows]
        response = np.empty_like(jac)
        response[..., :3] = np.einsum('rsij,rsj->rsi', inv_inertia[env, ends], jac[..., :3])
        response[..., 3:] = inv_mass[env, ends, None] * jac[..., 3:]
        diagonal = np.sum(jac * response, axis=(1, 2))
        for group in groups:
            for step in range(iterations):
                for local in group:
                    if diagonal[local] <= 0:
                        continue
                    row = rows[local]
                    pair = ends[local]
                    speed = np.sum(jac[local] * velocity[env, pair])
                    old = impulse[env, row]
                    new = old - (speed + bias[env, row]) / diagonal[local]
                    if unilateral[env, row]:
                        new = np.maximum(new, 0)
                    impulse[env, row] = new
                    delta[env, step, row] = new - old
                    velocity[env, pair] += (new - old) * response[local]
    velocity[~dynamic] = cvel[~dynamic]
    return IslandStep(body_island, row_island, impulse, delta, velocity)
