"""Tracking error of one body per environment to a target pose and velocity, with running RMS and peak, for
``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames
from neuron_sim.sensors.wiring.view_material_points import body_motion


def run(sim, device, xpos, xquat, opt, body_id, target_xpos, target_xquat, target_velocity, dt=None,
        valid=None, state=None, reset_ids=(), velocity=None):
    """Body ``body_id`` (an id or name, or ``[nenv]`` of them) against targets ``[nenv, 3]``, ``[nenv, 4]`` and
    ``[nenv, 6]``. An id outside ``[0, nbody)`` raises OutOfRangeError.

    The pose is the body's current ``xpos`` and ``xquat``; its velocity ``[nenv, 6]`` (linear then
    angular, world, at the body origin) comes from the current state through ``view_material_points``
    when not given. ``dt`` ``[nenv]`` weights this sample (the model timestep when None); ``valid``
    ``[nenv]`` defaults to all true. Pass the returned ``state`` back to continue the statistics.
    Returns ``TrajectoryErrorView``.
    """
    nenv, dtype = xpos.shape[0], xpos.dtype
    rows = np.arange(nenv)
    body = np.broadcast_to(_frames.element_ids('body', body_id, xpos.shape[1], sim._model), (nenv,))
    if velocity is None:
        linear, angular = body_motion(sim, device)
        velocity = np.concatenate((linear[rows, body], angular[rows, body]), axis=-1)
    dt = np.full(nenv, opt.timestep, dtype) if dt is None else np.ascontiguousarray(np.broadcast_to(dt, (nenv,)), dtype)
    valid = np.ones(nenv, bool) if valid is None else np.asarray(valid, bool)
    return ops.run("trajectory_error_view", np.ascontiguousarray(xpos[rows, body]),
                   np.ascontiguousarray(xquat[rows, body]), np.asarray(velocity, dtype),
                   *(np.asarray(value, dtype) for value in (target_xpos, target_xquat, target_velocity)), dt, valid,
                   state=state, reset_ids=reset_ids, device=device)
