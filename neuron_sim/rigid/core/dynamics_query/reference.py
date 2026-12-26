"""NumPy dynamics query from the current COM frame."""

import numpy as np

from neuron_sim.rigid.core.dynamics_query.static import BINDING as BINDING
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.rigid.core.crb import reference as crb
from neuron_sim.rigid.core.rne import reference as rne
from neuron_sim.rigid.tendons.tendon_bias import reference as tendon_bias


def run(model, frame):
    roots = model.body_rootid[frame.body_ids]
    offset = frame.points - frame.subtree_com[np.arange(frame.nenv), roots]
    active = body_dof_mask(model)[frame.body_ids, :, None]
    angular = frame.cdof[..., :3]
    linear = frame.cdof[..., 3:] + np.cross(angular, offset[:, None, :])
    mass = _support.full_m(model, crb.run(model, frame))

    armed = bool(np.any(model.tendon_armature))

    def bias(state):
        # The step adds the tendon-armature bias after Newton-Euler (segment tendon_bias); so does the query.
        state = rne.run(model, com_vel.run(model, state))
        return (tendon_bias.run(model, state) if armed else state).qfrc_bias

    gravity = bias(frame.replace(qvel=np.zeros_like(frame.qvel)))
    return frame.replace(jacp=linear * active, jacr=angular * active, mass=mass,
                         gravity=gravity, coriolis=bias(frame) - gravity)
