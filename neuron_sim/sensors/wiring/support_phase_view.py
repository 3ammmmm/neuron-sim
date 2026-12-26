"""Gait phases of support ends from their normal loads: ``sim.query("support_phase_view", ...)``.

Binds the simulation's ``time``. The normal load of each end is the caller's ``normal_load``
``(nenv, ends)`` or, with ``geom_group`` (one end per group), the normal load per group on the support
plane from ``view_support_wrench`` over the current contacts (``ngroup``, ``capacity``, ``origin`` and
``quat`` as there). The caller carries the phase state: pass the previous result back as ``state``.
The operator has no array-level device entry, so the phase update runs its NumPy reference on the host on
every device, in the precision of the simulation. ``device`` (the simulation's) only runs
``view_support_wrench`` when the loads come from ``geom_group``.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import view_support_wrench as support_wrench

NAME = 'support_phase_view'


def run(sim, time, device, *, high, low, min_duration=0, state=None, active=None, sampled=None, reset_ids=(),
        normal_load=None, geom_group=None, ngroup=None, capacity=None, origin=None, quat=None):
    """Advance the support phases by the current frame and return ``SupportPhase``; nothing is written.

    ``high``, ``low``, ``min_duration``, ``state``, ``active``, ``sampled`` and ``reset_ids`` are those of
    the operator; give ``normal_load`` or ``geom_group``, not both.
    """
    if (normal_load is None) == (geom_group is None):
        raise ValueError(f'{NAME}: give normal_load or geom_group (the current contacts), not both')
    if normal_load is None:
        normal_load = support_wrench.run(sim, device, geom_group=geom_group, ngroup=ngroup, capacity=capacity,
                                         origin=origin, quat=quat).normal_load
    normal_load = np.ascontiguousarray(np.asarray(normal_load, time.dtype))
    return ops.reference(NAME)(normal_load, time, high, low, min_duration, state=state, active=active,
                                sampled=sampled, reset_ids=reset_ids)
