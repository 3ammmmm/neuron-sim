"""The cloth-rigid exchange of one step computed by cloth_rigid_coupling.

Switched on with ``Options(link, variant='cloth_rigid_coupling')``.

The links resolved from the exchange ports become, environment by environment, the (node0, node1, node2, body)
bindings of the operator. Its attachment loads and targets replace the exchange outputs; the link commits them
as it commits the exchange (cloth node loads, and the link reactions through the generalized rigid load). The
operator's own cloth and free-body motion is not committed.
"""

import numpy as np

from neuron_sim import ops


def resolve(inputs):
    """The live links of the exchange ports: (active_id (env, link), face slot (env, link)).

    A link is live when it is active, its face ID is an active face and its seam is -1 or an active seam;
    the others get active_id -1.
    """
    attachment_id = inputs['attachment_id']
    shape = attachment_id.shape
    face_active = np.broadcast_to(inputs['face_active'], inputs['face_id'].shape)
    seam_active = np.broadcast_to(inputs['seam_active'], inputs['seam_id'].shape)
    active = np.broadcast_to(inputs['active'], shape)
    face, seam = (np.broadcast_to(inputs[name], shape) for name in ('attachment_face', 'attachment_seam'))
    active_id = np.full(shape, -1, np.int64)
    slot = np.zeros(shape, np.int64)
    for env in range(shape[0]):
        faces = {int(key): index for index, key in enumerate(inputs['face_id'][env]) if face_active[env, index]}
        seams = {int(key) for index, key in enumerate(inputs['seam_id'][env]) if seam_active[env, index]}
        for link in np.flatnonzero(active[env]):
            if face[env, link] in faces and (seam[env, link] == -1 or seam[env, link] in seams):
                active_id[env, link] = attachment_id[env, link]
                slot[env, link] = faces[int(face[env, link])]
    return active_id, slot


def bodies(model, dtype):
    """Body masses and principal inertia matrices of the model, as the operator's free-body inputs."""
    inertia = np.zeros((model.nbody, 3, 3), dtype)
    inertia[:, np.arange(3), np.arange(3)] = model.body_inertia
    return np.asarray(model.body_mass, dtype), inertia


def links(inputs, active_id, slot, env):
    """Bindings and per-link arrays of one environment's live links, in link order."""
    rows = np.flatnonzero(active_id[env] >= 0)
    shape = active_id.shape
    bindings = np.column_stack((inputs['faces'][env, slot[env, rows]],
                                np.broadcast_to(inputs['body'], shape)[env, rows])).astype(np.int64)
    dtype = inputs['position'].dtype
    values = {name: np.broadcast_to(np.asarray(inputs[name], dtype), shape + tail)[env, rows][None]
              for name, tail in (('weights', (3,)), ('local_offset', (3,)), ('stiffness', ()), ('damping', ()))}
    return rows, bindings, values


def run(model, inputs, mass, fixed, body_fixed, dt, launch=None):
    """Exchange outputs (the cloth_rigid_exchange ``Exchange`` fields) for one step of the cloth-rigid link."""
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.reference import Exchange

    position = inputs['position']
    dtype = position.dtype
    nenv, nlink = inputs['attachment_id'].shape
    active_id, slot = resolve(inputs)
    body_mass, inertia = bodies(model, dtype)
    if launch is None:
        coupled = ops.reference('cloth_rigid_coupling')
    else:
        coupled = ops.locate('cloth_rigid_coupling', 'kernel').cloth_rigid_coupling
    options = {} if launch is None else {'launch': launch}
    link = {name: np.zeros((nenv, nlink, 3), dtype) for name in Exchange._fields[1:6]}
    node_force = np.zeros_like(position)
    body_force = np.zeros_like(inputs['xpos'])
    body_torque = np.zeros_like(body_force)
    live = np.arange(position.shape[1]) < np.broadcast_to(inputs['count'], (nenv,))[:, None]
    for env in range(nenv):
        rows, bindings, values = links(inputs, active_id, slot, env)
        if not rows.size:
            continue
        row = slice(env, env + 1)
        result = coupled(position[row], inputs['velocity'][row], mass[row], inputs['xpos'][row], inputs['xquat'][row],
                         inputs['body_velocity'][row], inputs['omega'][row], body_mass, inertia, bindings,
                         values['weights'], values['local_offset'], values['stiffness'], values['damping'], dt,
                         fixed=fixed[row] | ~live[row], body_fixed=np.ascontiguousarray(body_fixed[row]), **options)
        attachment = result.attachment
        for name, value in (('point_position', attachment.point_position),
                            ('point_velocity', attachment.point_velocity),
                            ('target_position', result.target_position), ('target_velocity', result.target_velocity),
                            ('point_force', attachment.point_force)):
            link[name][env, rows] = value[0]
        node_force[env] = attachment.node_force[0]
        body_force[env] = attachment.anchor_force[0]
        body_torque[env] = attachment.anchor_torque[0]
    return Exchange(active_id, **link, node_force=node_force, body_force=body_force, body_torque=body_torque)
