"""Binds the simulation's sensor readings to view_circular_stats: circular mean and concentration per group."""

import numpy as np

from neuron_sim import ops


def run(samples, device, *, group_ids, periods, channels=None, **options):
    """Reduce periodic sensordata channels (angles, phases) of the current frame per group.

    ``channels`` selects the sensordata columns (default all); ``group_ids`` gives one group per
    selected column and ``periods`` one period per group. ``options`` are the keyword arguments of
    ``view_circular_stats`` (``weights``, ``mask``, ``unwrapped``, ``history_valid``,
    ``reset_ids``); pass ``unwrapped`` and ``history_valid`` of the previous result to continue the
    unwrapped history. Returns the ``CircularStats``; nothing is written to the simulation.
    """
    if channels is not None:
        samples = samples[:, np.asarray(channels)]
    return ops.run('view_circular_stats', samples, group_ids, periods, device=device, **options)
