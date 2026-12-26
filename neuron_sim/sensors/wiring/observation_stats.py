"""Binds the simulation's sensor readings to observation_stats: running per-channel statistics of sensordata."""

import numpy as np

from neuron_sim import ops


def run(obs, device, *, count=None, mean=None, m2=None, channels=None, **options):
    """Merge the current sensordata frame into the caller's running statistics and normalize it.

    ``channels`` selects sensordata columns (default all). ``count``, ``mean`` and ``m2`` are the
    fields of the previous result; without them the statistics start at zero. ``options`` are the
    keyword arguments of ``observation_stats`` (``mask``, ``update``, ``clip``). Returns the
    ``StatsResult``; nothing is written to the simulation.
    """
    if channels is not None:
        obs = obs[:, np.asarray(channels)]
    given = [field is not None for field in (count, mean, m2)]
    if any(given) and not all(given):
        raise ValueError('observation_stats: pass count, mean and m2 together, or none of them')
    if not any(given):
        width = obs.shape[1]
        count, mean, m2 = np.zeros(width, np.int64), np.zeros(width, obs.dtype), np.zeros(width, obs.dtype)
    return ops.run('observation_stats', obs, count, mean, m2, device=device, **options)
