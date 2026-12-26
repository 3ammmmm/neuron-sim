"""Contact motion and signed friction work per slot and per geometry pair, from the current simulation state."""

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.core.contact_slip_view import reference as _reference
from neuron_sim.contact.wiring import _state, nonconvex_mesh


def run(sim, device, generation=None, previous=None, reset=None, local_force=None):
    """Return the ``ContactSlipView`` of ``contact_slip_view`` for the current contact slots.

    The slots, body velocities and subtree centres come from the simulation state; the load on
    geom 2 of each slot comes from the solved rows through ``contact_force`` (``local_force``
    (nenv, ncon_max, 6) replaces it when given). The timestep is the model's. ``generation``
    (nenv,) defaults to zeros; ``reset`` (nenv,) bool discards the history of those rows. Pass the
    returned ``pairs`` back as ``previous`` on the next call to accumulate work over a contact.

    Geom ids name MJCF geoms. On a Sim with decomposed meshes the slots' piece ids are mapped to their
    source geoms (``nonconvex_mesh.source_geoms``) and the bodies are looked up in the source-geom body
    table (``nonconvex_mesh.source_bodies``), so the keys of ``pairs`` and the ``previous`` history use MJCF
    geom ids, and the contacts of all pieces of one mesh with one other geom accumulate on one key.

    An environment with an active slot whose inputs are not finite (it diverged) is held on every
    device: its slots report inactive and zero, and its open pair records of ``previous`` are carried
    unchanged (``contact_slip_view.reference.hold_rows``). The other environments are computed as usual.
    """
    data, geom_bodyid = _inputs(sim)
    if local_force is None:
        local_force = _state.local_force(sim)
    if generation is None:
        generation = np.zeros(data.nenv, np.int64)
    stalled = _reference.stalled_rows(sim._model, data, local_force, geom_bodyid)
    if stalled.any():
        local_force = np.array(local_force, copy=True)
        local_force[stalled] = 0
        data.contact_cand[stalled] = -1
        for name in ('cvel', 'subtree_com', 'contact_pos'):
            getattr(data, name)[stalled] = 0
        data.contact_frame[stalled] = np.eye(3, dtype=data.contact_frame.dtype)
    view = ops.run('contact_slip_view', sim._model, data, local_force, sim._model.opt.timestep, generation,
                   previous=previous, reset=reset, geom_bodyid=geom_bodyid, device=device)
    return _reference.hold_rows(view, stalled, previous, reset)


def _inputs(sim):
    """The host batch the operator reads and its body table, on MJCF geom ids.

    Returns ``(data, geom_bodyid)``: on a model without decomposed meshes ``contact_geom`` and
    ``geom_bodyid`` are the model's (``geom_bodyid`` is ``None``, the operator's default).
    """
    data = _state.batch(sim, 'contact_cand', 'contact_geom', 'contact_pos', 'contact_frame', 'cvel', 'subtree_com')
    if not nonconvex_mesh.decomposed(sim._model):
        return data, None
    data.contact_geom = nonconvex_mesh.source_geoms(sim._model, data.contact_geom)
    return data, np.asarray(nonconvex_mesh.source_bodies(sim._model))
