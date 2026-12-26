"""Binds the simulation's sensor readings to group_observation_stats: running statistics per environment group."""

import numpy as np

from neuron_sim import ops


def run(obs, device, *, group_ids, count=None, mean=None, m2=None, ngroup=None, channels=None, **options):
    """Merge the current sensordata frame into the caller's per-group statistics and normalize it.

    ``group_ids`` gives one group per environment. ``channels`` selects sensordata columns (default
    all). ``count``, ``mean`` and ``m2`` are the ``(G, C)`` fields of the previous result; without
    them the statistics start at zero for ``ngroup`` groups (default the largest group id plus one).
    ``options`` are the keyword arguments of ``group_observation_stats`` (``mask``, ``frozen``,
    ``reset_ids``, ``clip``). Returns the ``StatsResult``; nothing is written to the simulation.

    The operator has no array-level device entry, so the query runs its NumPy reference on the host on
    every device, in the precision of the simulation; ``device`` (the simulation's) is not used.
    """
    if channels is not None:
        obs = obs[:, np.asarray(channels)]
    given = [field is not None for field in (count, mean, m2)]
    if any(given) and not all(given):
        raise ValueError('group_observation_stats: pass count, mean and m2 together, or none of them')
    if not any(given):
        if ngroup is None:
            ngroup = int(np.max(group_ids, initial=-1)) + 1
        shape = (ngroup, obs.shape[1])
        count, mean, m2 = np.zeros(shape, np.int64), np.zeros(shape, obs.dtype), np.zeros(shape, obs.dtype)
    return ops.run('group_observation_stats', obs, group_ids, count, mean, m2, device='reference', **options)
