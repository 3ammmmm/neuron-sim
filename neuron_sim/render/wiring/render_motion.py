"""Two-frame screen motion of the simulation's rigid bodies, one packed instance per body and camera channel."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.export.render_motion.reference import MotionFrame


def run(xpos, xmat, device, world_to_clip, local_points, previous=None, camera_id=None, reset=False,
        body_ids=None):
    """Return ``{'motion': RenderMotion, 'frame': MotionFrame}``.

    ``world_to_clip`` is ``(nenv, C, 4, 4)`` for C camera channels (for example the
    ``view_projection`` of ``external_camera_packet``); ``camera_id`` ``(nenv, C)`` defaults to the
    channel index. Every channel packs the selected bodies (all by default) with the body index as
    instance ID and the body pose as transform. ``frame`` is the current frame; pass it back as
    ``previous`` on the next call. Without ``previous`` there is no history.
    """
    world_to_clip = np.asarray(world_to_clip)
    nenv, ncam = world_to_clip.shape[:2]
    ids = np.arange(xpos.shape[1]) if body_ids is None else np.asarray(body_ids)
    transform = np.concatenate((xmat[:, ids], xpos[:, ids, :, None]), axis=-1)
    if camera_id is None:
        camera_id = np.arange(ncam)
    current = MotionFrame(np.broadcast_to(ids.astype(np.int32), (nenv, ncam, ids.size)).copy(),
                          np.broadcast_to(transform[:, None], (nenv, ncam, *transform.shape[1:])).copy(),
                          np.full((nenv, ncam), ids.size, np.int32), world_to_clip,
                          np.broadcast_to(np.asarray(camera_id, np.int32), (nenv, ncam)).copy())
    if previous is None:
        previous, reset = current, True
    motion = ops.run('render_motion', current, previous, local_points, reset=reset, device=device)
    return {'motion': motion, 'frame': current}
