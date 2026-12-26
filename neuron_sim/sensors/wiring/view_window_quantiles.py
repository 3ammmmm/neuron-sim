"""Duration-weighted quantiles of caller-carried observation rings over a window that ends at the simulation time."""

import numpy as np

from neuron_sim import ops


def run(time, device, ring, cursor, length, timestamps, episode, current_episode, window, levels, *, now=None,
        present=None, threshold=3):
    """Return the ``WindowQuantiles`` of ``view_window_quantiles``.

    ``now`` defaults to each environment's current simulation time; ``now`` and ``window`` are scalars
    or (nenv,), taken in the ring's precision. Nothing is written to the simulation.
    """
    shape = (len(ring),)
    now = np.broadcast_to(np.asarray(time if now is None else now, ring.dtype), shape).copy()
    window = np.broadcast_to(np.asarray(window, ring.dtype), shape).copy()
    return ops.run("view_window_quantiles", ring, cursor, length, timestamps, episode, current_episode, now, window,
                   levels, present=present, threshold=threshold, device=device)
