"""Binds the simulation's controls and actuator control ranges to action_routing and returns the routed controls."""

import numpy as np

from neuron_sim import ops


def run(action, routes, slots, baseline, ctrladr, ctrllimited, ctrlrange, device, disabled=None, reset_ids=()):
    """Route one frame of policy actions onto the control slots, starting from the current ``ctrl``.

    ``routes`` and ``slots`` are the ``Route`` and ``Slot`` items of ``action_routing``, one slot per
    control address. The bound of a slot is its actuator's control range when the actuator is control
    limited and unbounded otherwise. Returns ``ctrl``, ``clipped`` and ``valid``; ``ctrl`` replaces the
    simulation's controls.
    """
    bounds = np.full((baseline.shape[1], 2), [-np.inf, np.inf], dtype=baseline.dtype)
    limited = np.asarray(ctrllimited).astype(bool)
    bounds[np.asarray(ctrladr)[limited]] = np.asarray(ctrlrange)[limited]
    action = np.asarray(action, dtype=baseline.dtype)
    ctrl, clipped, valid = ops.run('action_routing', action, baseline, routes, slots, bounds, device=device,
                                   disabled=disabled, reset_ids=reset_ids)
    return {'ctrl': ctrl, 'clipped': clipped, 'valid': valid}
