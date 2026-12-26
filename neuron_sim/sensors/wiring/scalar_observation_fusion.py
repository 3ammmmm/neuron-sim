"""Binds the simulation's sensor readings and timestep to scalar_observation_fusion: scalar Kalman filters."""

import numpy as np

from neuron_sim import ops


def run(observation, opt, device, *, channels, process_variance, bias, measurement_variance, dt=None, **options):
    """Fuse several sensordata columns per estimated channel into the caller's filter state.

    ``channels`` is ``(C, S)``: for each estimated channel the sensordata columns of its ``S``
    sources (a ``(C,)`` vector is one source per channel). The frame becomes ``observation (E, C,
    S)``. ``dt`` is the time since the previous call (default the model timestep, for one call per
    step). ``options`` are the keyword arguments of ``scalar_observation_fusion`` (``valid``,
    ``state``, ``active``, ``reset``); pass ``state`` of the previous result. Returns the
    ``FusionResult``; nothing is written to the simulation.
    """
    channels = np.asarray(channels)
    if channels.ndim == 1:
        channels = channels[:, None]
    if channels.ndim != 2:
        raise ValueError('scalar_observation_fusion: channels must be (C,) or (C, S) sensordata columns')
    dt = opt.timestep if dt is None else dt
    return ops.run('scalar_observation_fusion', observation[:, channels], dt, process_variance, bias,
                   measurement_variance, device=device, **options)
