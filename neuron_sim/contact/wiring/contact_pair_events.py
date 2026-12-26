"""Start, stay and end events per contacting geometry pair, from the solved contact slots of a simulation."""

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring import _state, nonconvex_mesh


def run(sim, device, generation=None, previous=None, local_force=None):
    """Return the ``ContactFrame`` of ``contact_pair_events`` for the current contacts.

    Slots with ``contact_cand >= 0`` are packed, in slot order, into a dense prefix per environment
    (``ncon`` of them), as the operator expects. The normal impulse of a slot is its normal force
    times the model timestep; the force comes from the solved rows through ``contact_force``
    (``local_force`` (nenv, ncon_max, 6) replaces it when given). ``generation`` (nenv,) defaults to
    zeros. Pass the returned frame back as ``previous`` on the next call to continue the events.

    Events name MJCF geom ids: on a Sim with decomposed meshes the contacts of all pieces of one mesh
    count as contacts of that mesh geom.

    An environment whose contact forces are not finite (it diverged on its last step) is not advanced:
    it reports no new events on this call, and its open events of ``previous`` (phases ``start`` and
    ``stay``) are carried unchanged, so they continue once its forces are finite again. The other
    environments are computed as usual.
    """
    fields = _state.raw(sim, 'contact_cand', 'contact_geom')
    fields['contact_geom'] = nonconvex_mesh.source_geoms(sim._model, fields['contact_geom'])
    if local_force is None:
        local_force = _state.local_force(sim)
    active = fields['contact_cand'] >= 0
    nenv = active.shape[0]
    dt = sim._model.opt.timestep
    env, slot = np.nonzero(active)
    dense = np.cumsum(active, axis=1)[env, slot] - 1
    geom = np.zeros_like(fields['contact_geom'])
    impulse = np.zeros(active.shape, local_force.dtype)
    geom[env, dense] = fields['contact_geom'][env, slot]
    impulse[env, dense] = local_force[env, slot, 0] * local_force.dtype.type(dt)
    if generation is None:
        generation = np.zeros(nenv, np.int64)
    ncon = active.sum(axis=1)
    stalled = ~np.isfinite(impulse).all(axis=1)
    if stalled.any():
        impulse[stalled] = 0
        ncon = np.where(stalled, 0, ncon)
    frame = ops.run('contact_pair_events', geom, ncon, impulse, generation, dt, previous, device=device)
    if not stalled.any():
        return frame
    events = list(frame.events)
    for env in np.flatnonzero(stalled):
        prior = () if previous is None else previous.events[env]
        events[env] = tuple(event for event in prior if event.phase != 'end')
    return frame._replace(events=tuple(events))
