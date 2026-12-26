"""Integrate caller-carried observation rings over a time window that ends at the simulation time."""

import numpy as np

from neuron_sim import ops


def run(time, device, ring, cursor, length, timestamps, *, start=None, end=None, duration=None, present=None,
        reset_ids=()):
    """Return the ``ObservationWindowResult`` of ``observation_window``.

    ``end`` defaults to each environment's current simulation time; give either ``start`` or the window
    ``duration`` (``start = end - duration``). Bounds are scalars or (nenv,), taken in the ring's
    precision. Nothing is written to the simulation.
    """
    if (start is None) == (duration is None):
        raise ValueError("observation_window: give either start or duration")
    shape = (len(ring),)
    end = np.broadcast_to(np.asarray(time if end is None else end, ring.dtype), shape).copy()
    if start is None:
        start = end - np.asarray(duration, ring.dtype)
    start = np.broadcast_to(np.asarray(start, ring.dtype), shape).copy()
    return ops.run("observation_window", ring, cursor, length, timestamps, start, end, present=present,
                   reset_ids=reset_ids, device=device)
