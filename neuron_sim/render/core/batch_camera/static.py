"""Pinhole frame binding and immutable, geom-local terrain surfaces."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime.layout_render import RENDER_SEGMENTS, ray_geom_mask
from neuron_sim.render.core.raster import static as raster
from neuron_sim.render.core import render_mesh
from neuron_sim.types import GeomType

BINDING = replace(raster.BINDING, segment='batch_camera')


def _terrain(model, asset):
    rows, cols = model.hfield_nrow[asset], model.hfield_ncol[asset]
    half_x, half_y, scale, base = model.hfield_size[asset]
    start = model.hfield_adr[asset]
    grid = np.empty((rows, cols, 3), model.dtype)
    grid[..., 0] = np.linspace(-half_x, half_x, cols)
    grid[..., 1] = np.linspace(-half_y, half_y, rows)[:, None]
    grid[..., 2] = model.hfield_data[start:start + rows * cols].reshape(rows, cols) * scale
    cells = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].reshape(-1, 1, 1)
    faces = cells + np.array([[0, 1, cols + 1], [0, cols + 1, cols]])
    top = grid.reshape(-1, 3)[faces.reshape(-1, 3)]
    rim = np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    foot = rim.copy()
    foot[:, 2] = -base
    corners = np.stack((foot, np.roll(foot, -1, axis=0), np.roll(rim, -1, axis=0), rim), axis=1)
    sides = corners[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    bottom = render_mesh._flat_mesh(GeomType.PLANE, (half_x, half_y, 0))[:, ::-1]
    bottom[..., 2] = -base
    return np.concatenate((top, sides, bottom)).astype(model.dtype)


def prepare_terrain(model):
    """Populate the default render table without changing ray or collision assets."""
    def build():
        terrain = model.geom_type == GeomType.HFIELD
        visible = terrain & ray_geom_mask(model)
        rgba, materials = model.geom_rgba.copy(), model.geom_matid.copy()
        rgba[terrain, 3], materials[terrain] = 0, -1
        ordinary = replace(model, sizes=dict(model.sizes, nhfield=0),
                           arrays=dict(model.arrays, geom_rgba=rgba, geom_matid=materials))
        mesh = render_mesh.make_render_mesh(ordinary)
        if not visible.any():
            return mesh
        parts = np.split(mesh.tri_vert, mesh.geom_triadr[1:])
        for geom in np.flatnonzero(visible):
            parts[geom] = _terrain(model, model.geom_dataid[geom])
        counts = np.array(list(map(len, parts)), np.int32)
        offsets = counts.cumsum(dtype=np.int32) - counts
        ids = np.repeat(np.arange(model.ngeom, dtype=np.int32), counts)
        vertices = np.concatenate(parts)
        normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        np.divide(normals, length, out=normals, where=length > 0)
        colors = model.geom_rgba[ids, :3]
        for array in (vertices, normals, ids, offsets, counts, colors):
            array.setflags(write=False)
        return render_mesh.RenderMesh(vertices, normals, ids, offsets, counts, colors, mesh.plane_geom)

    return model.cache(('render_mesh', RENDER_SEGMENTS), build)
