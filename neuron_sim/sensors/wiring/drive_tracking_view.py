"""Tracking statistics of drive commands against the drives' lengths: ``sim.query("drive_tracking_view", ...)``.

The sample stream is the simulation's ``actuator_length``, one sample per actuator at ``data.time`` (the
quantity a position drive tracks); ``samples`` replaces it with the caller's own ``DriveEvents``.
``commands`` is the caller's ``DriveEvents`` of new targets since the previous call (default none).
``band`` and ``hold`` are required; ``state`` is the ``state`` of the previous result (the caller carries
it) and ``reset`` drops rows before ingestion. Samples must advance strictly per drive: query once per
step. The operator has no array-level device entry, so the query runs its NumPy reference on the host on
every device, in the precision of the simulation; ``device`` (the simulation's) is not used.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.observation.drive_tracking_view.reference import DriveEvents


def run(time, actuator_length, device, band, hold, commands=None, samples=None, state=None, reset=False):
    nenv, nu = actuator_length.shape
    dtype = actuator_length.dtype
    if samples is None:
        samples = DriveEvents(np.tile(np.arange(nu, dtype=np.int32), (nenv, 1)),
                              np.repeat(time.astype(dtype)[:, None], nu, axis=1), actuator_length)
    if commands is None:
        commands = DriveEvents(np.zeros((nenv, 0), np.int32), np.zeros((nenv, 0), dtype), np.zeros((nenv, 0), dtype))
    return ops.run('drive_tracking_view', commands, samples, nu, band=band, hold=hold, state=state, reset=reset,
                   device='reference')
