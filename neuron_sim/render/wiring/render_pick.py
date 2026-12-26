"""Picks the nearest geom and its world point at given pixels of the published camera images."""

import numpy as np

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms


def run(sim, depth, geomid, cam_xpos, cam_xmat, cam_fovy, device, queries, near=0, far=np.inf):
    """Return ``RenderPick(instance_id, primitive_id, valid, world_pos)`` for ``queries``.

    ``queries`` is integer ``(nenv, nquery, 3)`` rows of (camera, column, row) from the top left. The
    published raster images are one layer per pixel; the geom id is both the instance and the primitive,
    every hit geom is eligible and the intrinsics are those of the raster pinhole (square pixels from
    ``cam_fovy``, principal point at the image centre). ``near`` and ``far`` bound the axial depth.
    The render topic must publish the images (``Options(lighting=True)``, or texture with them); without
    them the depth and geom ids hold their layout values and every pick comes back invalid.
    The ids are MJCF geom ids: on a Sim with contact ``Options(nonconvex=...)`` a pixel of any convex piece
    of a split mesh picks its MJCF geom, as contacts and camera segmentation report it.
    """
    height, width = depth.shape[2:4]
    focal = height / (2 * np.tan(np.deg2rad(np.asarray(cam_fovy, np.float64)) / 2))
    intrinsics = np.stack((focal, focal, np.full_like(focal, width / 2), np.full_like(focal, height / 2)),
                          axis=-1).astype(depth.dtype)
    ids = source_geoms(sim._model, geomid)[..., None]
    layer = np.int32(1)
    return ops.run('render_pick', depth[..., None], ids, ids, True, True, layer, layer, cam_xpos, cam_xmat,
                   intrinsics, queries, near, far, device=device)
