"""Pack per-environment line-search histories for host-side replay."""

from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class EvaluationTrace:
    """Chronological rows (alpha, relative cost, slope, curvature), including the origin."""

    points: np.ndarray
    lo_index: int
    hi_index: int


@dataclass(frozen=True)
class BudgetPorts:
    trial_alpha: np.ndarray
    trial_cost: np.ndarray
    slope: np.ndarray
    curvature: np.ndarray
    done_before: np.ndarray
    budget: np.ndarray
    lo_index: np.ndarray
    hi_index: np.ndarray
    source_index: np.ndarray


def pack_budget_ports(traces, adopted_indices, width):
    """Return environment-major ports. Indices are zero-based; budget counts real rows."""
    width = index(width)
    lanes = list(zip(traces, adopted_indices, strict=True))
    if not lanes or width < 1:
        raise ValueError('expected at least one environment and a positive port width')
    shape = (len(lanes), width)
    dtype = np.asarray(lanes[0][0].points).dtype
    columns = tuple(np.zeros(shape, dtype=dtype) for _ in range(4))
    done_before = np.ones(shape, dtype=np.int32)
    budget, lo_index, hi_index, source_index = (np.empty(len(lanes), dtype=np.int32) for _ in range(4))
    for env, (trace, adopted) in enumerate(lanes):
        points = np.asarray(trace.points)
        if points.ndim != 2 or points.shape[1] != 4 or points.dtype != dtype:
            raise ValueError('expected four point fields of a common dtype')
        count = len(points)
        if count > width:
            raise ValueError(f'environment {env}: {count} evaluations exceed port width {width}')
        indices = tuple(map(index, (trace.lo_index, trace.hi_index, adopted)))
        if not all(0 <= offset < count for offset in indices):
            raise ValueError(f'environment {env}: index outside evaluated prefix of length {count}')
        for column, values in zip(columns, points.T, strict=True):
            column[env, :count] = values
        done_before[env, :count] = 0
        budget[env] = count
        lo_index[env], hi_index[env], source_index[env] = indices
    return BudgetPorts(*columns, done_before, budget, lo_index, hi_index, source_index)
