"""Lag correlation of two sensordata channels of a caller-carried ``observation_history`` ring (``sim.query``)."""

import numpy as np

from neuron_sim import ops


def histories(ring, cursor, length):
    """The ring's frames oldest first, ``(nenv, capacity, width)``, and which of them hold a frame ``(nenv, capacity)``.

    ``cursor`` is the next slot each environment writes and ``length`` the number of frames it holds, as
    ``observation_history`` returns them; slots not yet written come first and are marked missing.
    """
    nenv, capacity, _ = ring.shape
    steps = np.arange(capacity)
    order = (np.asarray(cursor)[:, None] + steps) % capacity
    present = steps[None] >= capacity - np.asarray(length)[:, None]
    return np.take_along_axis(ring, order[..., None], axis=1), np.ascontiguousarray(present)


def run(sensordata, device, *, ring, cursor, length, first, second, min_lag, max_lag, min_overlap=2):
    """Compare sensordata column ``first`` at time t with column ``second`` at t + lag, over the ring's frames.

    ``ring``, ``cursor`` and ``length`` are those of the ``HistoryResult`` that
    ``sim.tool("observation_history")`` returns with its default fields (one sensordata frame per call);
    the ring width must be the model's sensordata width. Frames are taken oldest first; slots the ring
    has not filled yet are missing samples. ``min_lag``, ``max_lag`` and ``min_overlap`` are those of
    ``view_channel_lag``. Returns its ``LagResult``; nothing is written to the simulation.
    """
    width = sensordata.shape[1]
    if ring.ndim != 3 or ring.shape[0] != len(sensordata) or ring.shape[2] != width:
        raise ValueError(f"view_channel_lag: ring must be (nenv, capacity, {width}) sensordata frames of "
                         "observation_history")
    for column in (first, second):
        if isinstance(column, bool) or not isinstance(column, (int, np.integer)) or not 0 <= column < width:
            raise ValueError(f"view_channel_lag: first and second are sensordata columns in [0, {width})")
    frames, present = histories(ring, cursor, length)
    return ops.run("view_channel_lag", np.ascontiguousarray(frames[..., first]),
                   np.ascontiguousarray(frames[..., second]), min_lag, max_lag, first_valid=present,
                   second_valid=present, min_overlap=min_overlap, device=device)
