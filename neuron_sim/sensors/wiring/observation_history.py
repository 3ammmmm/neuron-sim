"""Append the current simulation frame to caller-carried observation rings and read it back at requested ages."""

import numpy as np

from neuron_sim import ops


def _frame(sim, fields):
    """The named simulation fields of every environment, flattened per environment and joined in order."""
    values = sim.read(*fields)
    parts = [values[name].reshape(len(values[name]), -1) for name in fields]
    if len({part.dtype for part in parts}) > 1:
        raise ValueError(f"observation fields {fields} do not share one dtype")
    return np.concatenate(parts, axis=1)


def run(sim, device, ring=None, cursor=None, length=None, ages=(0,), *, fields=("sensordata",), capacity=None,
        active=None, reset_ids=(), fill_value=0):
    """Return the ``HistoryResult`` of ``observation_history`` for the current frame.

    The frame is the named simulation fields (``sensordata`` by default; ``("time",)`` gives a ring of
    sample times), flattened per environment and joined in order. Pass the previous result's ``ring``,
    ``cursor`` and ``length``, or ``capacity`` alone to start from empty rings. Nothing is written to the
    simulation.
    """
    obs = _frame(sim, fields)
    if ring is None:
        if capacity is None or cursor is not None or length is not None:
            raise ValueError("observation_history: give ring, cursor and length, or capacity to start empty rings")
        ring = np.zeros((len(obs), capacity, obs.shape[1]), obs.dtype)
        cursor = np.zeros(len(obs), np.int64)
        length = np.zeros(len(obs), np.int64)
    elif capacity is not None:
        raise ValueError("observation_history: capacity starts empty rings; it is not given with a ring")
    return ops.run("observation_history", obs, ring, cursor, length, np.asarray(ages), active=active,
                   reset_ids=reset_ids, fill_value=fill_value, device=device)
