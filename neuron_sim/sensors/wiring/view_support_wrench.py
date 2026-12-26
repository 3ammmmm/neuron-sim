"""Support loads on a plane from the current contacts or given wrenches: ``sim.query("view_support_wrench", ...)``.

With ``geom_group`` the measured point wrenches are the contacts of the last solved frame, from the
operator ``contact_report`` (:func:`contact_wrenches`): each contact record gives two channels, the
force on its first geometry (minus the reported force) and the force on its second geometry (the
reported force), both at the contact point. A channel counts for the group of its geometry. The
report carries forces only, so the torque of every channel about its point is zero. Otherwise the
caller gives the wrenches as the operator takes them (``pos``, ``force``, ``torque``, ``group``).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import contact_report

NAME = 'view_support_wrench'


def contact_wrenches(sim, device, geom_group, capacity=None):
    """Point wrenches of the current contacts on geometries with a group: ``(pos, force, torque, group, valid)``.

    ``geom_group`` gives each geometry its group id, ``-1`` for none: one entry per MJCF geom, the ids
    ``contact_report`` names (``ngeom`` entries, or one per source geom on a Sim with decomposed meshes). ``capacity``
    is that of ``contact_report``. Arrays are ``(nenv, 2 * records, ...)``: first the side of each
    record's first geometry, then the side of its second geometry; ``valid`` marks present records
    whose geometry has a group (the group id of the others is 0).
    """
    geom_group = np.asarray(geom_group)
    if geom_group.shape != (contact_report.geom_count(sim),) or geom_group.dtype.kind not in 'iu':
        raise ValueError(f'{NAME}: geom_group is one integer group id per MJCF geometry (-1 for none)')
    report = contact_report.run(sim, device, geom_ids=(), capacity=capacity)
    present = report.geom >= 0
    ids = np.where(present, geom_group[np.maximum(report.geom, 0)], -1)
    pos = np.concatenate((report.pos, report.pos), axis=1)
    force = np.concatenate((-report.force, report.force), axis=1)
    group = np.concatenate((ids[..., 0], ids[..., 1]), axis=1)
    valid = group >= 0
    return pos, force, np.zeros_like(pos), np.where(valid, group, 0).astype(np.int32), valid


def plane(nenv, dtype, origin=None, quat=None):
    """The support plane per environment: ``origin`` ``(3,)`` or ``(nenv, 3)`` (default the world origin) and
    unit ``quat`` ``(4,)`` or ``(nenv, 4)`` (default the world axes, normal +z)."""
    origin = np.zeros(3) if origin is None else origin
    quat = np.array([1., 0., 0., 0.]) if quat is None else quat
    return (np.ascontiguousarray(np.broadcast_to(np.asarray(origin, dtype), (nenv, 3))),
            np.ascontiguousarray(np.broadcast_to(np.asarray(quat, dtype), (nenv, 4))))


def run(sim, device, *, geom_group=None, ngroup=None, capacity=None, origin=None, quat=None, pos=None, force=None,
        torque=None, group=None, valid=None):
    """Support force, moment about ``origin``, normal load and centre of pressure per group, in plane axes.

    Give ``geom_group`` (contacts of the current frame) or ``pos``, ``force`` and ``group`` (and optionally
    ``torque`` about ``pos``, zero by default, and ``valid``) as the operator documents them, not both.
    ``ngroup`` defaults to one more than the largest group id. ``origin`` and ``quat`` place the plane
    (:func:`plane`). Returns ``SupportWrench``; nothing is written.
    """
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    if (geom_group is None) == (pos is None):
        raise ValueError(f'{NAME}: give geom_group (the current contacts) or pos, force and group, not both')
    if geom_group is not None:
        if force is not None or torque is not None or group is not None or valid is not None:
            raise ValueError(f'{NAME}: force, torque, group and valid come from the contacts with geom_group')
        pos, force, torque, group, valid = contact_wrenches(sim, device, geom_group, capacity)
        largest = np.max(geom_group, initial=-1)
    else:
        if force is None or group is None:
            raise ValueError(f'{NAME}: pos needs force and group')
        pos, force = (np.ascontiguousarray(np.asarray(value, dtype)) for value in (pos, force))
        torque = np.zeros_like(pos) if torque is None else np.ascontiguousarray(np.asarray(torque, dtype))
        group = np.asarray(group)
        largest = np.max(group, initial=-1)
    ngroup = int(largest) + 1 if ngroup is None else ngroup
    origin, quat = plane(nenv, dtype, origin, quat)
    return ops.run(NAME, pos, force, torque, group, origin, quat, ngroup=ngroup, valid=valid, device=device)
