"""Deliver caller-filled observation packets on the simulation's frame clock."""

import numpy as np

from neuron_sim import ops


def run(time, opt, device, values, present, generation, sequence, sample_time, arrival, timeout, state=None, *,
        now=None, reset_ids=()):
    """Return the ``PacketView`` of ``observation_packet_view`` for the current frame.

    The packet table (values, present and the packet metadata) is the caller's. Times are integer
    frame counts: ``now`` defaults to each environment's simulation time divided by the timestep,
    rounded. Pass the previous result as ``state``. Nothing is written to the simulation.
    """
    if now is None:
        now = np.rint(np.asarray(time, np.float64) / opt.timestep).astype(np.int64)
    return ops.run("observation_packet_view", values, present, generation, sequence, sample_time, arrival, now,
                   timeout, state, reset_ids=reset_ids, device=device)
