"""Target coordinates kept continuous while the reference frame switches between bodies, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames


def run(device, xpos, xquat, frame_bodies, target_body, valid=None, priority=None, state=None, reset_ids=(),
        sim=None):
    """Candidate frames are the current poses of ``frame_bodies`` (``[C]`` or ``[nenv, C]``, one body is one
    frame); the target is the current pose of ``target_body`` (scalar or ``[nenv]``); poses are ``xpos`` then
    ``xquat``. Bodies are ids or names; an id outside ``[0, nbody)`` (``-1`` included) raises
    ``OutOfRangeError``.

    ``valid`` ``[nenv, C]`` marks observed frames (all when None); ``priority`` ``[C]`` or ``[nenv, C]``
    lists frame slots best first (slot order when None). Pass the returned ``state`` back on the next
    call. Returns ``HandoverResult``.
    """
    nenv = xpos.shape[0]
    rows = np.arange(nenv)
    nbody, model = xpos.shape[1], None if sim is None else sim._model
    frames = np.atleast_1d(_frames.element_ids('body', frame_bodies, nbody, model))
    frames = np.broadcast_to(frames, (nenv, frames.shape[-1]))
    target = np.broadcast_to(_frames.element_ids('body', target_body, nbody, model), (nenv,))
    poses = np.concatenate((xpos, xquat), axis=-1)
    count = frames.shape[1]
    valid = np.ones((nenv, count), bool) if valid is None else np.asarray(valid, bool)
    priority = np.arange(count) if priority is None else priority
    return ops.run("view_frame_handover", np.ascontiguousarray(poses[rows[:, None], frames]),
                   np.ascontiguousarray(poses[rows, target]), valid, priority, state=state, reset_ids=reset_ids,
                   device=device)
