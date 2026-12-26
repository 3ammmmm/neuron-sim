"""Shared raster tile directions; camera convention follows layout_render.

References: homogeneous triangle coordinates and the reference camera_rays; no source
is copied. Corners bound pixel centres, including partially filled edge tiles.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout_render import _hw, screen_tiles


class RasterTiles(NamedTuple):
    corners: np.ndarray
    centers: np.ndarray


def make_raster_tiles(m):
    """Cached read-only (ncam,ntile,4,3) corners and (ncam,ntile,3) centres.

    All directions are unnormalised (x,y,-1). Tile order is screen_tiles order.
    """
    def build():
        height, width = _hw(m)
        tiles = screen_tiles(height, width)
        indices = tiles.indices
        row = np.where(tiles.valid, indices // max(width, 1), height)
        col = np.where(tiles.valid, indices % max(width, 1), width)
        top, left = row.min(axis=1), col.min(axis=1)
        bottom = np.where(tiles.valid, row, -1).max(axis=1) + 1
        right = np.where(tiles.valid, col, -1).max(axis=1) + 1
        rows = np.stack((top, top, bottom, bottom), axis=-1)
        cols = np.stack((left, right, right, left), axis=-1)
        pitch = (2 * np.tan(np.deg2rad(m.cam_fovy) / 2) / max(height, 1)).astype(m.dtype)

        def directions(rows, cols):
            result = np.empty((m.ncam, *rows.shape, 3), dtype=m.dtype)
            result[..., 0] = (cols - width / 2) * pitch[:, None, None]
            result[..., 1] = (height / 2 - rows) * pitch[:, None, None]
            result[..., 2] = -1
            result.setflags(write=False)
            return result

        corners = directions(rows, cols)
        centers = directions(tiles.centers[:, :1], tiles.centers[:, 1:])[:, :, 0]
        return RasterTiles(corners, centers)

    return m.cache("raster_setup.tiles", build)
