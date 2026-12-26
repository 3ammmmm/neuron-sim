"""The cloth-rigid step computed by cloth_wet_anchor: ``Options(link, variant=ops.Use('cloth_wet_anchor', ...))``.

Environment by environment, the current face slots and the per-face ``moisture`` state of the link give the
operator's wet membrane, and the live links of the exchange ports give its (node0, node1, node2, body)
bindings. Its committed cloth motion replaces the link's cloth advance; its attachment loads and targets
replace the exchange outputs, and the link commits their reactions through the generalized rigid load. The
operator's own free-body motion is not committed.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import cloth_rigid_coupling

CONSTANTS = ('reference', 'alpha_warp', 'alpha_weft', 'warp', 'weft', 'shear')
# The other Options field this variant needs: the per-face moisture state of the link.
OPTIONS = ('moisture',)


def run(model, inputs, mass, fixed, body_fixed, moisture, dt, constants, launch=None):
    """(exchange outputs, committed cloth fields) for one step of the cloth-rigid link.

    The cloth fields are the committed motion and forces of ``ClothNodeStep`` and ``triangle_force``, the wet
    membrane force of every face corner."""
    from neuron_sim.cloth.core.cloth_node_step.reference import ClothNodeStep
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.reference import Exchange

    position = inputs['position']
    dtype = position.dtype
    nenv, nlink = inputs['attachment_id'].shape
    nnode = position.shape[1]
    active_id, slot = cloth_rigid_coupling.resolve(inputs)
    body_mass, inertia = cloth_rigid_coupling.bodies(model, dtype)
    if launch is None:
        wet = ops.reference('cloth_wet_anchor', 'cloth_wet_anchor')
    else:
        wet = ops.locate('cloth_wet_anchor', 'kernel').cloth_wet_anchor
    options = {} if launch is None else {'launch': launch}
    material = {name: np.asarray(constants[name], dtype) for name in CONSTANTS}
    live = np.arange(nnode) < np.broadcast_to(inputs['count'], (nenv,))[:, None]
    face_active = np.broadcast_to(inputs['face_active'], inputs['face_id'].shape)
    link = {name: np.zeros((nenv, nlink, 3), dtype) for name in Exchange._fields[1:6]}
    loads = {name: np.zeros_like(inputs['xpos']) for name in ('body_force', 'body_torque')}
    node_force = np.zeros_like(position)
    motion = {name: np.zeros_like(position) for name in ClothNodeStep._fields}
    membrane = np.zeros((nenv, *inputs['faces'].shape[1:], 3), dtype)
    for env in range(nenv):
        row = slice(env, env + 1)
        faces = inputs['faces'][env].astype(np.int64)
        usable = (face_active[env] & (inputs['face_id'][env] >= 0)
                  & ((faces >= 0) & (faces < np.count_nonzero(live[env]))).all(axis=1))
        faces = np.where(usable[:, None], faces, 0)
        rows, bindings, values = cloth_rigid_coupling.links(inputs, active_id, slot, env)
        result = wet(material['reference'], faces, moisture[row], material['alpha_warp'], material['alpha_weft'],
                     material['warp'], material['weft'], material['shear'], position[row], inputs['velocity'][row],
                     mass[row], inputs['xpos'][row], inputs['xquat'][row], inputs['body_velocity'][row],
                     inputs['omega'][row], body_mass, inertia, bindings, values['weights'], values['local_offset'],
                     values['stiffness'], values['damping'], dt, enabled=usable[None], fixed=fixed[row] | ~live[row],
                     body_fixed=np.ascontiguousarray(body_fixed[row]), **options)
        attachment = result.attachment
        for name, value in (('point_position', attachment.point_position),
                            ('point_velocity', attachment.point_velocity),
                            ('target_position', result.target_position), ('target_velocity', result.target_velocity),
                            ('point_force', attachment.point_force)):
            link[name][env, rows] = value[0]
        node_force[env] = attachment.node_force[0]
        loads['body_force'][env] = attachment.anchor_force[0]
        loads['body_torque'][env] = attachment.anchor_torque[0]
        membrane[env] = result.wet.face_force[0]
        for name in ClothNodeStep._fields:
            motion[name][env] = getattr(result.cloth, name)[0]
    exchange = Exchange(active_id, **link, node_force=node_force, **loads)
    return exchange, dict(motion, triangle_force=membrane)
