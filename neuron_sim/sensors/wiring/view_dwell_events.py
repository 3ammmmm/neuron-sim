"""Binds the simulation's sensor readings and timestep to view_dwell_events: one-shot dwell events."""

import numpy as np

from neuron_sim import ops


def run(observation, opt, device, *, enter, exit, dwell, generation=None, dt=None, channels=None, **options):
    """Advance the caller's dwell events by the current sensordata frame.

    ``channels`` selects the sensordata columns (default all). ``dt`` is the time since the previous
    call (default the model timestep, for one call per step). ``generation`` is one integer per
    environment; a changed value clears that row's history (default zeros, a constant generation).
    ``options`` are the keyword arguments of ``view_dwell_events`` (``state``, ``valid``,
    ``reset``); pass ``state`` of the previous result. Returns the ``DwellResult``; nothing is
    written to the simulation.
    """
    if channels is not None:
        observation = observation[:, np.asarray(channels)]
    if generation is None:
        generation = np.zeros(len(observation), np.int64)
    dt = opt.timestep if dt is None else dt
    return ops.run('view_dwell_events', observation, enter, exit, dwell, dt, generation=generation,
                   device=device, **options)
