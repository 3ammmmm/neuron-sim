"""Instantaneous loads between current cloth material points and body anchors."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.loads.cloth_attachment.reference import cloth_attachment
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math


class Exchange(NamedTuple):
    active_id: np.ndarray
    point_position: np.ndarray
    point_velocity: np.ndarray
    target_position: np.ndarray
    target_velocity: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    body_force: np.ndarray
    body_torque: np.ndarray


def _slots(ids, enabled, name):
    slots = {}
    for slot in np.flatnonzero(enabled):
        key = ids[slot]
        if key < 0 or key in slots:
            raise ValueError(f'invalid or duplicate active {name} ID')
        slots[key] = slot
    return slots


def run(position, velocity, count, faces, face_id, face_active, seam_id, seam_active,
        xpos, xquat, body_velocity, omega, attachment_id, active, attachment_face,
        attachment_seam, body, weights, local_offset, stiffness, damping) -> Exchange:
    """Exchange spring/dashpot loads once, before either integrator.

    States are (env, node/body, xyz), xquat is unit wxyz. Current faces
    (env, face, 3) index the first count nodes in material corner order.
    Face/seam IDs and masks are (env, slot). Attachment IDs are (env, link);
    other link fields broadcast over these axes, with a trailing xyz for
    weights and local COM offsets. Body is a slot, face and seam are IDs.

    Enabled IDs must be unique within each family and environment. Missing
    or disabled faces and seams suppress a link; seam -1 means independent.
    Pass post-break seam_active. Suppressed links return -1 and zero vectors.
    Loads include supports; body torque is about the current world COM.
    """
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or any(
        state.dtype != dtype for state in (velocity, xpos, xquat, body_velocity, omega)
    ):
        raise TypeError('expected matching float32 or float64 states')
    batch = len(position)
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or xpos.ndim != 3 or len(xpos) != batch or xpos.shape[-1] != 3 or body_velocity.shape != xpos.shape
            or omega.shape != xpos.shape or xquat.shape != xpos.shape[:2] + (4,)):
        raise ValueError('inconsistent node or body states')
    for ids in (face_id, seam_id, attachment_id):
        if ids.ndim != 2 or len(ids) != batch:
            raise ValueError('expected (env, slot) IDs')
    if faces.shape != face_id.shape + (3,):
        raise ValueError('expected current triangle slots')
    shape = attachment_id.shape
    count = np.broadcast_to(count, (batch,))
    attachment_face, attachment_seam, body = (np.broadcast_to(field, shape) for field in (
        attachment_face, attachment_seam, body))
    if any(field.dtype.kind not in 'iu' for field in (
        count, faces, face_id, seam_id, attachment_id, attachment_face, attachment_seam, body
    )):
        raise TypeError('expected integer indices and IDs')
    if np.any((count < 0) | (count > position.shape[1])):
        raise ValueError('invalid live node count')
    face_active = np.broadcast_to(face_active, face_id.shape)
    seam_active = np.broadcast_to(seam_active, seam_id.shape)
    active = np.broadcast_to(active, shape)
    if any(mask.dtype != np.bool_ for mask in (face_active, seam_active, active)):
        raise TypeError('expected boolean masks')

    active_id = np.full(shape, -1, np.int64)
    face_slot = np.zeros(shape, int)
    for env in range(batch):
        triangles = _slots(face_id[env], face_active[env], 'face')
        seams = _slots(seam_id[env], seam_active[env], 'seam')
        for key, link in _slots(attachment_id[env], active[env], 'attachment').items():
            face = attachment_face[env, link]
            seam = attachment_seam[env, link]
            if face < 0 or seam < -1:
                raise ValueError('invalid attachment reference')
            if face in triangles and (seam == -1 or seam in seams):
                active_id[env, link] = key
                face_slot[env, link] = triangles[face]

    env, link = np.nonzero(active_id >= 0)
    nodes = faces[env, face_slot[env, link]]
    anchors = body[env, link]
    if np.any(nodes < 0) or np.any(nodes >= count[env, None]):
        raise IndexError('attachment outside live node prefix')
    if np.any(anchors < 0) or np.any(anchors >= xpos.shape[1]):
        raise IndexError('attachment outside body slots')

    def gather(field, tail=()):
        return np.broadcast_to(np.asarray(field, dtype=dtype), shape + tail)[env, link]

    def scatter(values):
        result = np.zeros(shape + (3,), dtype=dtype)
        result[env, link] = values
        return result

    targets = (env, anchors)
    arm = (_math.quat_to_mat(xquat[targets]) @ gather(local_offset, (3,))[..., None])[..., 0]
    target_position = scatter(xpos[targets] + arm)
    target_velocity = scatter(body_velocity[targets] + np.cross(omega[targets], arm))

    def flat(state):
        return state.reshape(1, -1, 3)

    bindings = np.column_stack((nodes.astype(int) + env[:, None] * position.shape[1],
                                anchors.astype(int) + env * xpos.shape[1]))
    loads = cloth_attachment(flat(position), flat(velocity), bindings, gather(weights, (3,)),
                             flat(xpos), flat(body_velocity), gather(stiffness), gather(damping),
                             offset=arm, angular_velocity=flat(omega))
    return Exchange(active_id, scatter(loads.point_position[0]), scatter(loads.point_velocity[0]),
                    target_position, target_velocity, scatter(loads.point_force[0]),
                    loads.node_force.reshape(position.shape), loads.anchor_force.reshape(xpos.shape),
                    loads.anchor_torque.reshape(xpos.shape))
