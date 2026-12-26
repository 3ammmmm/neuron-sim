"""Explicit reference-tetrahedron heat diffusion stability budget."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.thermal.fem_aniso_conduction.reference import _geometry
from neuron_sim.fem.core.fem_tet_deformation import _edges


class FemHeatStepBudget(NamedTuple):
    invalid_tets: np.ndarray
    element_matrix: np.ndarray
    row_abs_sum: np.ndarray
    spectral_bound: np.ndarray
    stable_dt: np.ndarray
    required_substeps: np.ndarray
    substeps: np.ndarray
    substep_dt: np.ndarray
    insufficient: np.ndarray


def fem_heat_step_budget(reference, tets, axes, conductivity, nodal_capacity, dt, max_substeps, *, fixed=False):
    """Bound forward Euler steps for C T' = -K T on the free nodes.

    Reference (node, 3) and capacity (env, node) share a floating dtype.
    Material axis columns and principal values broadcast over (env, tet).
    Fixed and zero-capacity nodes hold temperature. The free operator is
    similar to symmetric PSD C^-1/2 K C^-1/2, so its infinity norm bounds
    the largest eigenvalue. Zero norm imposes no step limit.

    dt and integer max_substeps are scalar or per environment. A short
    budget schedules only a prefix of the required equal steps, never a
    longer step. Zero duration or zero allocation schedules no work.
    """
    if reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError('expected reference (node, 3)')
    if nodal_capacity.ndim != 2 or nodal_capacity.shape[1] != len(reference):
        raise ValueError('expected nodal_capacity (env, node)')
    dtype = reference.dtype
    if dtype not in (np.float32, np.float64) or nodal_capacity.dtype != dtype:
        raise TypeError('reference and capacity must share float32 or float64 dtype')
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tets (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= len(reference)):
        raise IndexError('tetrahedron node index out of bounds')

    nenv = len(nodal_capacity)
    batch = (nenv, len(tets))
    axes = np.broadcast_to(np.asarray(axes, dtype=dtype), (*batch, 3, 3))
    conductivity = np.broadcast_to(np.asarray(conductivity, dtype=dtype), (*batch, 3))
    dt = np.broadcast_to(np.asarray(dt, dtype=dtype), (nenv,))
    budget = np.broadcast_to(max_substeps, (nenv,))
    fixed = np.broadcast_to(fixed, nodal_capacity.shape)
    if fixed.dtype != np.bool_ or budget.dtype.kind not in 'iu':
        raise TypeError('expected boolean fixed and integer max_substeps')
    if not all(np.isfinite(value).all() for value in (reference, axes, conductivity, nodal_capacity, dt)):
        raise ValueError('expected finite inputs')
    if any(np.any(value < 0) for value in (conductivity, nodal_capacity, dt, budget)):
        raise ValueError('expected nonnegative conductivity, capacity, dt and budget')
    if np.any(abs(axes.swapaxes(-1, -2) @ axes - np.eye(3, dtype=dtype)) > 16 * np.finfo(dtype).eps):
        raise ValueError('expected orthonormal material axes')

    determinant, inverse = _geometry(_edges(reference, tets))
    gradients = np.concatenate((-inverse.sum(axis=1, keepdims=True), inverse), axis=1)
    projected = gradients @ axes
    element = (projected * conductivity[..., None, :]) @ projected.swapaxes(-1, -2)
    element *= (abs(determinant) / 6)[:, None, None]

    pairs = np.stack(np.broadcast_arrays(tets[:, :, None], tets[:, None, :]), axis=-1)
    unique, slots = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    entries = np.zeros((nenv, len(unique)), dtype=dtype)
    np.add.at(entries.T, slots.ravel(), element.reshape(nenv, len(tets) * 16).T)
    rows, columns = unique.T
    free = ~fixed & (nodal_capacity > 0)
    row_sum = np.zeros_like(nodal_capacity)
    np.add.at(row_sum.T, rows, np.where(free[:, columns], abs(entries), 0).T)
    row_sum = np.divide(row_sum, nodal_capacity, out=np.zeros_like(row_sum), where=free)
    bound = row_sum.max(axis=1, initial=0)
    stable = np.divide(2, bound, out=np.full_like(bound, np.inf), where=bound > 0)
    counts = np.maximum(np.ceil(dt / stable), dt > 0)
    if not np.isfinite(counts).all() or np.any(counts >= 2**63):
        raise OverflowError('required substeps exceed int64 range')
    required = counts.astype(np.int64)
    allocated = np.where(budget < required, budget.astype(np.int64), required)
    step = np.divide(dt, required.astype(dtype), out=np.zeros_like(dt), where=allocated > 0)
    return FemHeatStepBudget(determinant == 0, element, row_sum, bound, stable, required, allocated, step,
                             allocated < required)
