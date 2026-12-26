"""Sequential bounded allocations with a fixed total per environment."""

import numpy as np


def random_bounded_budget(lower, upper, total, quantiles, order, *, current, selected=None):
    """Return (parameters[E,D], committed[E]) without changing the inputs.

    Bounds, current and quantiles are [E,D]; total is [E]. All share float32
    or float64. Integer order[env, step] names the component to fill using
    quantiles[env, step] in [0,1], including fixed and final steps. This
    conditional construction is not uniform over the feasible polytope.

    Each selected row (default all) commits together. Invalid permutations,
    bounds, samples or infeasible totals retain the entire current row.
    """
    if lower.ndim != 2 or not lower.shape[1]:
        raise ValueError('expected at least one component per environment')
    nenv, width = lower.shape
    if lower.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64')
    for array in (upper, current, quantiles):
        if array.shape != lower.shape or array.dtype != lower.dtype:
            raise ValueError(f'expected {lower.dtype} array of shape {lower.shape}')
    if total.shape != (nenv,) or total.dtype != lower.dtype:
        raise ValueError('expected one total per environment in the bounds dtype')
    if order.shape != lower.shape or order.dtype.kind not in 'iu':
        raise ValueError('expected an integer permutation per environment')
    if selected is None:
        selected = np.ones(nenv, dtype=bool)
    if selected.shape != (nenv,) or selected.dtype != bool:
        raise ValueError('expected a boolean environment mask')

    valid = selected & (np.sort(order, axis=1) == np.arange(width)).all(axis=1)
    valid &= (np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)).all(axis=1)
    valid &= ((quantiles >= 0) & (quantiles <= 1)).all(axis=1) & np.isfinite(total)
    result = current.copy()
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        minimum = lower.sum(axis=1)
        maximum = upper.sum(axis=1)
        valid &= np.isfinite(minimum) & np.isfinite(maximum) & (minimum <= total) & (total <= maximum)
        at_min = valid & (total == minimum)
        at_max = valid & (total == maximum) & ~at_min
        result[at_min] = lower[at_min]
        result[at_max] = upper[at_max]

        rows = np.flatnonzero(valid & ~at_min & ~at_max)
        if not rows.size:
            return result, valid
        indices = order[rows]
        low = lower[rows[:, None], indices]
        high = upper[rows[:, None], indices]
        suffix_min = np.cumsum(low[:, ::-1], axis=1)[:, ::-1]
        suffix_max = np.cumsum(high[:, ::-1], axis=1)[:, ::-1]
        good = (np.isfinite(suffix_min) & np.isfinite(suffix_max)).all(axis=1)
        remaining = total[rows]
        candidate = np.empty_like(low)
        for step in range(width - 1):
            left = np.maximum(low[:, step], remaining - suffix_max[:, step + 1])
            right = np.minimum(high[:, step], remaining - suffix_min[:, step + 1])
            unit = quantiles[rows, step]
            value = np.where(unit == 1, right, left + unit * (right - left))
            good &= np.isfinite(value)
            candidate[:, step] = np.clip(np.minimum(value, right), low[:, step], high[:, step])
            remaining -= candidate[:, step]
        candidate[:, -1] = np.clip(remaining, low[:, -1], high[:, -1])
        good &= np.isfinite(remaining)
        valid[rows] = good
        result[rows[good, None], indices[good]] = candidate[good]
    return result, valid
