"""Binds the simulation's lights to instance_light_budget: budgeted direct lights per external-renderer instance."""

import numpy as np

from neuron_sim import ops


def run(light_xpos, light_xdir, light_type, light_cutoff, model_light_active, model_light_range,
        model_light_intensity, device, *, world_aabb, budget, instance_id, receive_mask=1, light_mask=1,
        light_id=None, light_range=None, light_intensity=None, light_active=None, previous=None, retention=0.,
        reset=False):
    """``instance_light_budget`` of external instance boxes against the simulation's lights.

    Light positions and emitted directions are the current ``light_xpos`` and ``light_xdir``; types,
    spot cutoff angles (the operator's ``outer_angle``) and switches are the model's. ``light_range``,
    ``light_intensity`` and ``light_active`` default to the model's values and ``light_id`` to the light
    index. ``world_aabb`` is a ``render_visibility`` result's bounds; masks default to one shared bit.
    ``previous`` is the ``history`` of the last call. Returns the operator's ``InstanceLightBudget``.
    """
    bounds = np.asarray(world_aabb)
    count = light_xpos.shape[1]
    return ops.run(
        'instance_light_budget', bounds, instance_id, receive_mask, budget,
        light_id=np.arange(count, dtype=np.int32) if light_id is None else light_id,
        light_type=np.asarray(light_type, np.int32), light_xpos=np.asarray(light_xpos, bounds.dtype),
        light_range=model_light_range if light_range is None else light_range,
        light_intensity=model_light_intensity if light_intensity is None else light_intensity,
        light_mask=light_mask, light_active=np.asarray(model_light_active, bool) if light_active is None
        else light_active, light_xdir=np.asarray(light_xdir, bounds.dtype), outer_angle=light_cutoff,
        previous=previous, retention=retention, reset=reset, device=device)
