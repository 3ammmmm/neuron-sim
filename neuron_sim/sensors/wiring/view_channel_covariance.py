"""Binds the simulation's sensor readings to view_channel_covariance: running channel covariance per group."""

import numpy as np

from neuron_sim import ops


def run(obs, device, *, channels, state=None, mask=None, **options):
    """Add the current sensordata frame as one sample to the caller's running channel covariance.

    ``channels`` is ``(G, C)``: the sensordata columns of each group, one row per group (a ``(C,)``
    vector is one group). The frame becomes ``obs (E, 1, G, C)``. ``state`` is the previous
    ``ChannelMoments`` (None starts empty). ``mask`` is ``(E, G, C)`` or ``(E, G)`` for this
    sample. ``options`` are the other keyword arguments of ``view_channel_covariance``
    (``reset_ids``). Returns the ``ChannelMoments``; nothing is written to the simulation.
    """
    channels = np.asarray(channels)
    if channels.ndim == 1:
        channels = channels[None]
    if channels.ndim != 2:
        raise ValueError('view_channel_covariance: channels must be (C,) or (G, C) sensordata columns')
    if mask is not None:
        mask = np.asarray(mask)[:, None]
    return ops.run('view_channel_covariance', obs[:, channels][:, None], state, mask=mask, device=device,
                   **options)
