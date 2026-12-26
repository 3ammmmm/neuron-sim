"""``noninertial_frame_load`` before every step: fictitious loads of a moving world frame, added to ``xfrc_applied``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.rigid.wiring.term_state import applied, com_motion


def entry(*, xipos, xmat, cvel, subtree_com, rootid, body_mass, body_inertia, xfrc_applied, load, device,
          acceleration, omega, alpha):
    """Replace the term's previous load in ``xfrc_applied`` with this step's fictitious loads; return the total.

    The simulation's world frame is the moving frame. ``acceleration`` (of its origin), ``omega`` and
    ``alpha`` (its angular velocity and acceleration) are given in its own axes, ``(3,)`` for every
    environment or ``(nenv, 3)``. Every body but the world body is loaded at its centre of mass
    (position ``xipos``, its centre-of-mass velocity and its angular velocity at the start of the
    step), with each environment's body records: ``body_mass`` ``(nenv, nbody)`` and ``body_inertia``
    ``(nenv, nbody, 3, 3)``, the central inertia in the body frame, turned to world axes with the body
    orientation ``xmat`` (``term_state.body_tables``: the per-environment records when declared, else the
    model's). ``load`` is the term's previous load; the result also holds the ``translation``,
    ``centrifugal``, ``coriolis`` and ``euler`` parts.
    """
    dtype = xfrc_applied.dtype
    nbody = xfrc_applied.shape[1]
    velocity, angular = com_motion(cvel, subtree_com, xipos, rootid)
    xmat = np.asarray(xmat)
    rotation = xmat.reshape(*xmat.shape[:2], 3, 3).astype(dtype, copy=False)
    inertia = rotation @ np.asarray(body_inertia, dtype) @ rotation.swapaxes(-1, -2)
    result = ops.run(
        'noninertial_frame_load', xipos, velocity, np.ascontiguousarray(body_mass, dtype), inertia, acceleration, omega,
        alpha, angular_velocity=angular, moment_origin=xipos, selected=np.arange(nbody) > 0, device=device)
    contribution = np.concatenate((result.force, result.moment), axis=-1)
    total, load = applied(xfrc_applied, load, contribution)
    return {'xfrc_applied': total, 'load': load, 'translation': result.translation,
            'centrifugal': result.centrifugal, 'coriolis': result.coriolis, 'euler': result.euler}
