"""Acceleration of a body-fixed point seen from the moving axes of a reference body, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import body_motion, origin_accelerations


def run(sim, device, xpos, xquat, cacc, ref_id, body_id, ref_point=None, body_point=None, linacc=None, angacc=None,
        linvel=None, angvel=None):
    """One reference and one observed body per environment, at the current ``xpos`` and ``xquat``.

    ``ref_id`` (``-1`` is the world) and ``body_id`` are scalars or ``[nenv]``; ``ref_point`` and
    ``body_point`` are ``[3]`` or ``[nenv, 3]`` in body axes (the origin when None). ``linacc`` and
    ``angacc`` ``[nenv, nbody, 3]``, ordinary world accelerations at the body origins, come from the
    step's ``cacc`` when not given: linear from ``view_material_points`` at the origin plus the model's
    gravity (``cacc`` carries minus gravity), angular the angular half of ``cacc``. The step computes
    ``cacc`` only for a model with an accelerometer, force, torque, framelinacc or frameangacc sensor;
    for any other model they must be given (ValueError otherwise). ``linvel`` and ``angvel``, world
    velocities at the body origins, come from the current state through ``view_material_points`` when
    not given. Returns ``RelativeAcceleration`` (linacc, angacc ``[nenv, 3]`` in reference axes).
    """
    nenv, dtype = xpos.shape[0], xpos.dtype
    if linacc is None or angacc is None:
        linear, angular = origin_accelerations(sim, device, "relative_acceleration_view", cacc)
        linacc = linear if linacc is None else linacc
        angacc = angular if angacc is None else angacc
    if linvel is None or angvel is None:
        origin_velocity, spin = body_motion(sim, device)
        linvel = origin_velocity if linvel is None else linvel
        angvel = spin if angvel is None else angvel
    points = [np.ascontiguousarray(np.broadcast_to(np.zeros(3) if point is None else point, (nenv, 3)), dtype)
              for point in (ref_point, body_point)]
    ids = [np.ascontiguousarray(np.broadcast_to(np.asarray(value), (nenv,))) for value in (ref_id, body_id)]
    return ops.run("relative_acceleration_view", xpos, xquat, *(np.asarray(value, dtype) for value in
                   (linvel, angvel, linacc, angacc)), *ids, *points, device=device)
