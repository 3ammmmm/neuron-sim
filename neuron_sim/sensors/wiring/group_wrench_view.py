"""Net force and moment of world loads per body group: ``sim.query("group_wrench_view", ...)``.

The loads are, by ``source``: ``'xfrc_applied'`` the applied body loads of the state (force, then
torque, acting at each body's centre of mass ``xipos``), ``'cfrc_ext'`` the external (contact and
applied) wrench of each body from the last step (torque, then force, about ``subtree_com`` of the
body's tree root; the step computes it only for a model with an acceleration-stage sensor), or the
caller's loads ``body_id``, ``force``, ``point`` and ``torque`` as the operator takes them. The
reference point of each group is the caller's ``ref_pos`` or the origin ``xpos`` of a reference body
``ref_body``; with ``local=True`` the components are in the axes ``ref_mat`` or ``xmat`` of that body.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.sensors.wiring.view_material_points import require_accelerations

NAME = 'group_wrench_view'
SOURCES = ('xfrc_applied', 'cfrc_ext')


def loads(sim, source, xfrc_applied, cfrc_ext, xipos, subtree_com):
    """The state's loads of ``source`` as the operator takes them: ``(body_id, force, point, torque)``, one slot
    per body (``(nenv, nbody)`` and ``(nenv, nbody, 3)``)."""
    model = sim._model
    if source == 'xfrc_applied':
        force, torque, point = xfrc_applied[..., :3], xfrc_applied[..., 3:], xipos
    elif source == 'cfrc_ext':
        require_accelerations(model.opt, model.sensor_type, NAME)
        force, torque = cfrc_ext[..., 3:], cfrc_ext[..., :3]
        point = subtree_com[:, np.asarray(model.body_rootid)]
    else:
        raise ValueError(f'{NAME}: source is one of {SOURCES} or the caller gives force, not {source!r}')
    body_id = np.broadcast_to(np.arange(model.nbody, dtype=np.int32), xipos.shape[:2])
    return tuple(np.ascontiguousarray(value) for value in (body_id, force, point, torque))


def run(sim, xfrc_applied, cfrc_ext, xipos, subtree_com, xpos, xmat, device, *, groups, ref_pos=None, ref_body=None,
        local=False, ref_mat=None, source='xfrc_applied', body_id=None, force=None, point=None, torque=None,
        source_id=None):
    """Sum the loads per group of ``groups`` ``(G, nbody)`` (boolean) about each group's reference point.

    Give ``ref_pos`` (``(G, 3)`` or ``(nenv, G, 3)``, world) or ``ref_body`` ``(G,)`` (ids or names; an id
    outside ``[0, nbody)`` raises OutOfRangeError). With ``local=True`` the result is in ``ref_mat``
    (``(G, 3, 3)`` or ``(nenv, G, 3, 3)``, local to world) or the axes of ``ref_body``. Caller loads: ``body_id`` ``(nenv, N)``, ``force``, ``point``, ``torque`` ``(nenv, N, 3)``
    and ``source_id`` as the operator documents them; they replace ``source``. Returns ``(nenv, G, 6)``,
    force then moment.
    """
    nenv, dtype = xipos.shape[0], xipos.dtype
    groups = np.asarray(groups)
    if (ref_pos is None) == (ref_body is None):
        raise ValueError(f'{NAME}: give ref_pos or ref_body, not both')
    if force is None:
        if body_id is not None or point is not None or torque is not None or source_id is not None:
            raise ValueError(f'{NAME}: caller loads need force')
        body_id, force, point, torque = loads(sim, source, xfrc_applied, cfrc_ext, xipos, subtree_com)
    else:
        if body_id is None or point is None:
            raise ValueError(f'{NAME}: caller loads need body_id, force and point')
        body_id = np.asarray(body_id)
        force, point = (np.ascontiguousarray(np.asarray(value, dtype)) for value in (force, point))
        torque = np.zeros_like(force) if torque is None else np.ascontiguousarray(np.asarray(torque, dtype))
        source_id = None if source_id is None else np.asarray(source_id)
    shape = (nenv, groups.shape[0])
    if ref_body is not None:
        ref_body = _frames.element_ids('body', ref_body, xpos.shape[1], sim._model)
        ref_pos = xpos[:, ref_body]
        if local and ref_mat is None:
            ref_mat = xmat[:, ref_body]
    ref_pos = np.ascontiguousarray(np.broadcast_to(np.asarray(ref_pos, dtype), (*shape, 3)))
    if local:
        if ref_mat is None:
            raise ValueError(f'{NAME}: local=True needs ref_mat or ref_body')
        ref_mat = np.ascontiguousarray(np.broadcast_to(np.asarray(ref_mat, dtype), (*shape, 3, 3)))
    elif ref_mat is not None:
        raise ValueError(f'{NAME}: ref_mat is used only with local=True')
    return ops.run(NAME, body_id, force, point, torque, groups, ref_pos, ref_mat=ref_mat, source_id=source_id,
                   device=device)
