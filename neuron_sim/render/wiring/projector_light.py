"""Light of pattern projectors added to the frame after the step, on the surface the step published.

Each projector is a lamp of its own (not a model light): pose, projection, colours and an RGB pattern given
with ``ops.Use('projector_light', ...)``. Its shadows compare with a depth map of the scene rendered by
shadow_depth_pass through the projector's own view and projection (``Options.shadow_size`` texels a side,
``Options.shadow_bias`` constant in normalized map depth); ``near`` and ``far`` are the axial distances of
the projection's depth range.

The term runs on the host on every device it is attached on: the maps are the NumPy reference of
shadow_depth_pass and the shading the NumPy reference of projector_light, on "cpu" and "simulator", as the
shadow step computes its maps. The kernels take whole maps and whole frames, which do not fit on-chip memory
at normal sizes (the default ``shadow_size`` of 256 is about 1 MB per partition for one map); "trainium"
refuses the term at attach. The shadow_depth_pass and projector_light kernels stay callable by name with
``ns.ops.run`` on maps and frames small enough for on-chip memory.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.render.wiring import frame, shadow_maps, statics


def run(raster_rgb, raster_depth, raster_geomid, raster_normal, render_rgb, render_depth, render_geomid, stat, sim,
        cam_xpos, cam_xmat, geom_xpos, geom_xmat, device, light_xpos, light_xmat, light_projection, near, far,
        light_diffuse, light_specular, texture):
    """Add the ``projector_light`` RGB of the projectors (positions (L,3) or (E,L,3), local-to-world rotations
    emitting along -Z (L,3,3) or (E,L,3,3), projections (L,4,4), near and far (L,), colours (L,3), patterns
    (L,H,W,3)) to the frame."""
    rgb, depth, geomid = frame.base('projector_light', stat, (raster_rgb, raster_depth, raster_geomid),
                                    (render_rgb, render_depth, render_geomid))
    dtype, nenv, model = rgb.dtype, rgb.shape[0], sim._model.cast(rgb.dtype)
    hit = frame.surface(model, raster_depth, raster_geomid, cam_xpos, cam_xmat)
    xpos = frame.per_env(light_xpos, nenv, dtype, 2)
    xmat = frame.per_env(light_xmat, nenv, dtype, 3)
    projection = np.asarray(light_projection, dtype)
    tri = shadow_maps.triangles(model, SimpleNamespace(geom_xpos=geom_xpos, geom_xmat=geom_xmat), dtype)
    view = shadow_maps._look(xmat.swapaxes(-1, -2), xpos)
    size = statics.chosen(stat, 'shadow_size')
    maps = depth_maps(model, tri, view, np.broadcast_to(projection, view.shape),
                      np.broadcast_to(np.asarray(near, dtype), xpos.shape[:2]),
                      np.broadcast_to(np.asarray(far, dtype), xpos.shape[:2]), size, device)
    result = ops.reference('projector_light')(
        hit.position, raster_normal, hit.view, hit.valid, hit.base_rgb, hit.specular, hit.shininess,
        light_xpos=xpos, light_xmat=xmat, light_projection=projection,
        light_diffuse=np.asarray(light_diffuse, dtype), light_specular=np.asarray(light_specular, dtype),
        texture=np.asarray(texture), depth=maps, bias=dtype.type(statics.chosen(stat, 'shadow_bias')[0]))
    return {'rgb': rgb + result.rgb.astype(dtype, copy=False), 'depth': depth, 'geomid': geomid}


def depth_maps(model, tri, view, projection, near, far, size, device):
    """The projectors' shadow_depth_pass maps: the NumPy reference on the host, on "cpu" and "simulator".

    The kernel takes the whole map (``size`` texels a side) in on-chip memory, which overflows at the default
    ``shadow_size``; "trainium", where nothing runs on the host, raises ``NotImplementedError`` (``Options``
    refuses the term there at attach).
    """
    if device not in ('reference', 'sim'):
        raise NotImplementedError(f'render Options.terms: the term projector_light is not available on {device}: its '
                                  'depth maps and shading run as NumPy references on the host, on cpu and simulator')
    return shadow_maps.depth_maps(model, tri, view, projection, near, far, size)
