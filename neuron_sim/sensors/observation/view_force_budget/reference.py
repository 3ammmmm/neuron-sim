"""Environment-major snapshots of signed generalized forces."""

from typing import NamedTuple

import numpy as np

SOURCES = ("qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator", "qfrc_constraint")


class ForceBudget(NamedTuple):
    terms: np.ndarray
    available: np.ndarray
    selected: np.ndarray
    unselected: np.ndarray
    residual: np.ndarray


def view_force_budget(data, dof_ids, source_mask, inertia, *, valid=None) -> ForceBudget:
    """Gather (env, request, source) terms, negating only qfrc_bias.

    Inertia is supplied in full (env, nv) coordinates. Integer requests are
    shared (request,) or per environment (env, request); duplicates keep their
    slots. Boolean masks in SOURCES order are shared, per environment, or per
    request (env, request, source). Missing fields contribute zero and clear
    their bit in the shared available vector. False valid rows ignore indices
    and return zeros. Residual is all signed forces minus inertia, independent
    of the mask; no Cartesian projection or dynamics solve is performed.
    """
    inertia = np.asarray(inertia)
    if inertia.ndim != 2 or inertia.shape[0] != data.nenv or inertia.dtype != data.dtype:
        raise ValueError("inertia must have Data dtype and shape (nenv, nv)")
    nenv, nv = inertia.shape
    valid = np.ones(nenv, dtype=bool) if valid is None else np.asarray(valid)
    if valid.dtype != np.bool_ or valid.shape != (nenv,):
        raise ValueError("valid must be a boolean vector of length nenv")
    rows = np.flatnonzero(valid)[:, None]
    ids = np.asarray(dof_ids)
    if ids.ndim == 1:
        ids = np.broadcast_to(ids, (nenv, ids.size))
    if ids.ndim != 2 or ids.shape[0] != nenv or (ids.size and ids.dtype.kind not in "iu"):
        raise ValueError("expected integer dof_ids of shape (count,) or (nenv, count)")
    shape = (*ids.shape, len(SOURCES))
    ids = ids[valid]
    if np.any(ids < 0) or np.any(ids >= nv):
        raise IndexError("dof_ids out of range")
    ids = ids.astype(np.intp, copy=False)

    mask = np.asarray(source_mask)
    if mask.dtype != np.bool_ or mask.shape not in ((len(SOURCES),), (nenv, len(SOURCES)), shape):
        raise ValueError("expected a boolean source_mask in SOURCES order")
    if mask.ndim == 2:
        mask = mask[:, None, :]

    terms = np.zeros(shape, dtype=data.dtype)
    available = np.zeros(len(SOURCES), dtype=bool)
    for index, name in enumerate(SOURCES):
        field = getattr(data, name, None)
        if field is None:
            continue
        if field.shape != inertia.shape or field.dtype != data.dtype:
            raise ValueError(f"{name} must match inertia shape and dtype")
        available[index] = True
        values = field[rows, ids]
        terms[valid, :, index] = -values if name == "qfrc_bias" else values

    selected = terms.sum(axis=-1, where=mask)
    unselected = terms.sum(axis=-1, where=~mask)
    residual = terms.sum(axis=-1)
    residual[valid] -= inertia[rows, ids]
    return ForceBudget(terms, available, selected, unselected, residual)
