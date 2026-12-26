"""Read-only grouped views of supplied world-space loads."""

import numpy as np


def group_wrench_view(body_id, force, point, torque, groups, ref_pos, *, ref_mat=None, source_id=None):
    """Return (E,G,6) force then moment about each group's reference point.

    body_id and optional source_id are integer (E,N) arrays. Sources are
    labels, not keys: each slot contributes its signed world force and free
    torque at point (all (E,N,3)). Reverse both vectors for a reaction.
    Shared boolean groups (G,B) select bodies, including world if selected;
    out-of-range ids are padding. ref_pos (E,G,3) is in world coordinates.
    Supply local-to-world ref_mat (E,G,3,3) for local components.
    """
    if body_id.ndim != 2 or body_id.dtype.kind not in 'iu':
        raise ValueError('expected an integer body_id matrix')
    if source_id is not None and (source_id.shape != body_id.shape or source_id.dtype.kind not in 'iu'):
        raise ValueError('source_id must label each load with an integer')
    if groups.ndim != 2 or groups.dtype != np.bool_:
        raise ValueError('expected boolean group-by-body membership')
    dtype = force.dtype
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 loads')
    shape = (body_id.shape[0], groups.shape[0])
    for field in (force, point, torque):
        if field.shape != body_id.shape + (3,) or field.dtype != dtype:
            raise ValueError('inconsistent load shape or precision')
    if ref_pos.shape != shape + (3,) or ref_pos.dtype != dtype:
        raise ValueError('expected a matching reference point per environment and group')
    if ref_mat is not None and (ref_mat.shape != shape + (3, 3) or ref_mat.dtype != dtype):
        raise ValueError('expected a matching rotation per environment and group')

    rows, slots = np.nonzero((body_id >= 0) & (body_id < groups.shape[1]))
    group, load = np.nonzero(groups[:, body_id[rows, slots]])
    source = rows[load], slots[load]
    target = rows[load], group
    applied = force[source]
    moment = torque[source] + np.cross(point[source] - ref_pos[target], applied)
    result = np.zeros(shape + (6,), dtype=dtype)
    np.add.at(result, target, np.concatenate((applied, moment), axis=-1))
    if ref_mat is not None:
        return (result.reshape(shape + (2, 3)) @ ref_mat).reshape(result.shape)
    return result
