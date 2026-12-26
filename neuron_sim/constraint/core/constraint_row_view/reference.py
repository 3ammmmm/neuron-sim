"""Source-wise snapshots of existing dense constraint rows."""

from typing import NamedTuple

import numpy as np


class ConstraintRowView(NamedTuple):
    row: np.ndarray
    efc_force: np.ndarray
    contribution: np.ndarray
    qfrc_constraint: np.ndarray
    count: np.ndarray
    overflow: np.ndarray


def constraint_row_view(efc_type, efc_id, nefc, efc_force, efc_J, sources, capacity, *, efc_active=None):
    """Gather (type, id) pairs of shape (query, 2) or (env, query, 2).

    nefc[env] bounds the valid prefix; for fixed slots pass the slot width
    in each environment and supply efc_active to exclude holes. Row fields
    have shape (env, slot), with a trailing dof axis for the dense Jacobian.
    Each (env, query) retains the first capacity matches in original order
    (row -1 and zero forces for padding). Count and generalized force include
    all matches, even when overflow is true.
    """
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('capacity must be a nonnegative integer')
    nenv, width, nv = efc_J.shape
    if any(field.shape != (nenv, width) for field in (efc_type, efc_id, efc_force)):
        raise ValueError('inconsistent constraint row shapes')
    if efc_force.dtype not in (np.float32, np.float64) or efc_J.dtype != efc_force.dtype:
        raise ValueError('expected matching float32 or float64 forces and Jacobian')
    nefc = np.asarray(nefc)
    if nefc.shape != (nenv,) or nefc.dtype.kind not in 'iu' or np.any(nefc < 0) or np.any(nefc > width):
        raise ValueError('nefc must contain one valid row extent per environment')
    active = np.arange(width) < nefc[:, None]
    if efc_active is not None:
        if efc_active.shape != active.shape or efc_active.dtype != np.bool_:
            raise ValueError('expected a boolean mask matching the row fields')
        active &= efc_active

    sources = np.asarray(sources)
    if sources.shape == (0,):
        sources = np.empty((0, 2), dtype=np.int32)
    if sources.ndim == 2:
        sources = np.broadcast_to(sources, (nenv, *sources.shape))
    if sources.ndim != 3 or sources.shape[::2] != (nenv, 2) or any(
        field.dtype.kind not in 'iu' for field in (sources, efc_type, efc_id)
    ):
        raise ValueError('expected integer source type and id pairs')

    shape = sources.shape[:2]
    count = np.zeros(shape, dtype=np.int32)
    row = np.full((*shape, capacity), -1, dtype=np.int32)
    force = np.zeros(row.shape, dtype=efc_force.dtype)
    contribution = np.zeros((*row.shape, nv), dtype=efc_force.dtype)
    total = np.zeros((*shape, nv), dtype=efc_force.dtype)
    for query in range(shape[1]):
        kind, owner = sources[:, query, :].T
        match = active & (efc_type == kind[:, None]) & (efc_id == owner[:, None])
        count[:, query] = match.sum(axis=1)
        env, slot = np.nonzero(match)
        values = efc_force[env, slot]
        terms = efc_J[env, slot] * values[:, None]
        np.add.at(total[:, query], env, terms)
        offsets = np.cumsum(count[:, query]) - count[:, query]
        rank = np.arange(env.size) - offsets[env]
        keep = rank < capacity
        dest = env[keep], query, rank[keep]
        row[dest] = slot[keep]
        force[dest] = values[keep]
        contribution[dest] = terms[keep]
    return ConstraintRowView(row, force, contribution, total, count, count > capacity)
