"""sleep_excitation in place of the force wake test of the sleep advance (any nonzero xfrc_applied).

With ``Sleep(wake="excitation", excitation=SleepExcitation(...))`` an applied wrench wakes a sleeping
island only when sleep_excitation finds the island's load (the summed norms of the velocity changes
the wrenches would cause in one step) at or above ``single_limit``, or that load plus ``decay`` times
the island's remembered load at or above ``accumulated_limit``. The islands are those of the last
frame (``body_island``); the wrench acts at the COM (xfrc_applied is force and COM torque). A wrench
on an awake body is applied by the advance as before; one that does not wake its island is dropped
with the frame's events. Extra state: ``sleep_activity_members`` and ``sleep_activity_load``, the
operator's History (cleared for reset environments).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime.layout import FieldSpec


def fields(nbody):
    """The extra state of ``nbody`` sleep bodies: the island membership and load remembered."""
    return (FieldSpec('sleep_activity_members', (nbody, nbody), 'bool', 'sleep_step', 'sleep_activity_members'),
            FieldSpec('sleep_activity_load', (nbody,), 'real', 'sleep_step', 'sleep_activity_load'))


def step(data, velocity, live, dt, *, decay, single_limit, accumulated_limit):
    """Wake hook of the sleep step: the bodies woken and the history to keep."""
    nbody = data.body_island.shape[1]
    members = data.body_island[:, None, :] == np.arange(nbody)[None, :, None]
    fresh = data.reset[:, None]
    history = ops.reference('sleep_excitation', 'History')(
        np.where(fresh[..., None], False, data.activity_members), np.where(fresh, 0, data.activity_load))
    result = ops.reference('sleep_excitation')(
        members, data.sleeping, data.fixed | ~live[:, None], data.xpos, data.xpos, data.xfrc_applied, data.inv_mass,
        data.inv_inertia, dt, decay=decay, single_limit=single_limit, accumulated_limit=accumulated_limit,
        history=history)
    kept = dict(activity_members=result.history.members,
                activity_load=result.history.activity.astype(data.activity_load.dtype))
    return result.wake, kept
