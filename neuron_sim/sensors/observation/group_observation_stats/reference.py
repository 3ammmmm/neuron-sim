"""Grouped running observation statistics."""

import numpy as np

from neuron_sim.sensors.observation.observation_stats.reference import StatsResult, observation_stats


def run(obs, group_ids, count, mean, m2, *, mask=None, frozen=None, reset_ids=(), clip=None) -> StatsResult:
    """Merge (E, C) observations into independent (G, C) states without mutation.

    Supply one group id per row. Start count, mean and centered sum m2 at
    zero; pass the returned state back for subsequent batches. Clear reset_ids
    first, even for frozen groups. A true frozen[g] suppresses updates only.
    Empty channels keep their state; a first single sample gives zero variance.

    As in observation_stats, mask selects rows or entries, a selected nonfinite
    value rejects the row, and invalid outputs are zero. Normalize in input order
    with the resulting group mean and population standard deviation (unit scale
    for zero variance, identity for unseen channels), then optionally clip.
    """
    if obs.ndim != 2 or count.ndim != 2 or count.shape[1] != obs.shape[1] or not count.shape[0]:
        raise ValueError("expected obs (E, C) and count (G, C) with at least one group")
    if mean.shape != count.shape or m2.shape != count.shape:
        raise ValueError("mean and m2 must match count shape")
    nenv, ngroup = len(obs), len(count)
    group_ids = np.asarray(group_ids)
    reset_ids = np.asarray(reset_ids)
    if group_ids.shape != (nenv,) or reset_ids.ndim != 1:
        raise ValueError("expected one group id per environment and a vector of reset ids")
    for ids in (group_ids, reset_ids):
        if ids.size and (ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= ngroup)):
            raise ValueError("group ids must be integers in range")
    frozen = np.zeros(ngroup, bool) if frozen is None else np.asarray(frozen)
    if frozen.shape != (ngroup,) or frozen.dtype != np.bool_:
        raise ValueError("frozen must be a boolean per group")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape not in ((nenv,), obs.shape):
            raise ValueError("mask must select rows or readings")

    total, center, squares = count.copy(), mean.copy(), m2.copy()
    if reset_ids.size:
        total[reset_ids] = center[reset_ids] = squares[reset_ids] = 0
    variance = np.empty_like(center)
    normalized = np.empty_like(obs)
    valid = np.empty(obs.shape, bool)
    bad = np.empty(nenv, bool)
    for group in range(ngroup):
        rows = group_ids == group
        result = observation_stats(
            obs[rows], total[group], center[group], squares[group],
            mask=None if mask is None else mask[rows], update=not frozen[group], clip=clip,
        )
        total[group], center[group], squares[group], variance[group] = result[:4]
        normalized[rows], valid[rows], bad[rows] = result[4:]
    return StatsResult(total, center, squares, variance, normalized, valid, bad)
