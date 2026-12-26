"""``body_drag_view`` before every step: drag on body-mounted sample points in an affine flow, added to ``xfrc_applied``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, com_motion, per_env


def entry(*, xpos, xmat, xipos, cvel, subtree_com, rootid, xfrc_applied, load, device,
          body_id, local_pos, material_mat, linear, quadratic, flow_velocity, flow_gradient):
    """Replace the term's previous load in ``xfrc_applied`` with this step's drag; return the total and the views.

    ``body_id`` ``(P,)`` names the body of every sample point; ``local_pos`` ``(P, 3)``,
    ``material_mat`` ``(P, 3, 3)``, ``linear`` and ``quadratic`` ``(P, 3)`` (or with a leading
    environment axis, or broadcastable) are as the operator takes them. ``flow_velocity`` ``(3,)`` and
    ``flow_gradient`` ``(3, 3)`` are the same in every environment, or ``(nenv, 3)`` and
    ``(nenv, 3, 3)``. Body velocities are those of the poses at the start of the step. ``load`` is the
    term's previous load; the result also holds the operator's ``relative_velocity``, ``point_force``
    and ``body_power``.
    """
    nenv, dtype = xfrc_applied.shape[0], xfrc_applied.dtype
    velocity, angular = com_motion(cvel, subtree_com, xipos, rootid)
    view = ops.run(
        'body_drag_view', xpos, xmat, xipos, velocity, angular, np.asarray(body_id), local_pos, material_mat,
        linear, quadratic, per_env(flow_velocity, nenv, 1, dtype), per_env(flow_gradient, nenv, 2, dtype),
        device=device)
    contribution = np.concatenate((view.body_force, view.body_torque), axis=-1)
    total, load = applied(xfrc_applied, load, contribution)
    return {'xfrc_applied': total, 'load': load, 'relative_velocity': view.relative_velocity,
            'point_force': view.point_force, 'body_power': view.body_power}
