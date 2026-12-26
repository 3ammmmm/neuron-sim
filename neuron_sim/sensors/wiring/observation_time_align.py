"""Sample caller-carried observation rings at the simulation time, or at given query times."""

import numpy as np

from neuron_sim import ops


def run(time, device, ring, cursor, length, timestamps, episode, current_episode, kinds, *, query=None, present=None,
        max_age=np.inf):
    """Return the ``TimeAlignResult`` of ``observation_time_align``.

    ``query`` (nenv, Q) defaults to one query per environment at its current simulation time. Query
    times are taken in the ring's precision. Nothing is written to the simulation.
    """
    query = time[:, None] if query is None else query
    return ops.run("observation_time_align", ring, cursor, length, timestamps, episode, current_episode,
                   np.asarray(query, ring.dtype), kinds, present=present, max_age=max_age, device=device)
