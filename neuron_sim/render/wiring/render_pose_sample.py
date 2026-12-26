"""Rigid body poses of the simulation as a pose commit, sampled against the previous commit at a display time."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_pose_sample.reference import PoseFrame


def frame(time, xpos, xquat, body_ids=None):
    """The current commit: one instance per selected body, the body index as its instance ID."""
    ids = np.arange(xpos.shape[1]) if body_ids is None else np.asarray(body_ids, np.int64)
    return PoseFrame(time, np.broadcast_to(ids, (len(time), ids.size)).copy(), xpos[:, ids], xquat[:, ids])


def run(time, xpos, xquat, device, display_time, previous=None, local_pos=0., local_mat=None, scale=1.,
        reset=False, body_ids=None):
    """Return ``{'sample': PoseSample, 'frame': PoseFrame}``.

    ``frame`` is the current commit; pass it back as ``previous`` on the next call. Without
    ``previous`` the current commit is its own history (no pair: the current poses are held).
    ``local_mat`` None is the identity rotation.
    """
    if local_mat is None:
        local_mat = np.eye(3)
    current = frame(time, xpos, xquat, body_ids)
    sample = ops.run('render_pose_sample', current, current if previous is None else previous, display_time,
                     local_pos, local_mat, scale, reset=reset, device=device)
    return {'sample': sample, 'frame': current}
