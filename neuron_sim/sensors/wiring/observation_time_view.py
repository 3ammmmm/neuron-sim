"""Read caller-carried scalar observation rings at the simulation time, or at a given query time."""

import numpy as np

from neuron_sim import ops


def run(now, device, ring, time, sample_id, episode_id, valid, cursor, current_episode, *, linear, query_time=None,
        max_age=np.inf, fill_value=0):
    """Return the ``ObservationTimeView`` of ``observation_time_view``.

    ``time`` is the rings' sample times; ``query_time`` (nenv,) defaults to each environment's current
    simulation time, taken in the ring's precision. Nothing is written to the simulation.
    """
    query_time = now if query_time is None else query_time
    return ops.run("observation_time_view", ring, time, sample_id, episode_id, valid, cursor, current_episode,
                   np.asarray(query_time, ring.dtype), linear=linear, max_age=max_age, fill_value=fill_value,
                   device=device)
