"""Shadow-mapped spot lights inside the lighting step (``Options(spotlight='shadow_map')``).

Every active, shadow-casting spot light with a cutoff below 89 degrees is shaded by spotlight_shading instead
of the step's cone: its cone (the light's cutoff as both half angles, a hard edge) and percentage-closer
shadows on a depth map of the scene, rendered by shadow_depth_pass from the light's perspective view
(``shadow_maps.light_views``, ``Options.shadow_size`` texels a side, ``Options.shadow_bias`` constant in
normalized map depth). spotlight_shading has no distance attenuation and no cone exponent. The other lights
keep the step's shading.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops
from neuron_sim.render.lighting.render_shadow_step.static import SPOT
from neuron_sim.render.wiring import shadow_maps, statics


def covered(model):
    """Bool (L,): the spot lights spotlight_shading shades."""
    mask = (np.asarray(model.light_type) == SPOT) & np.asarray(model.light_active, bool)
    mask &= np.asarray(model.light_castshadow, bool)
    return mask & (np.asarray(model.light_cutoff) < shadow_maps._CUTOFF)


def run(model, data, position, view, valid, surface, visibility):
    """``(visibility, rgb)``: the step's light weights without the covered spot lights, and their light (E,...,3)."""
    lights = np.flatnonzero(covered(model))
    dtype = position.dtype
    if not lights.size:
        return visibility, np.zeros_like(position)
    size = statics.selected(model, 'shadow_size')
    bias = statics.selected(model, 'shadow_bias')[0]
    tri = shadow_maps.triangles(model, data, dtype)
    points = shadow_maps.map_points(tri, SimpleNamespace(position=position, valid=valid))
    light_view, projection, near, far = shadow_maps.light_views(model, data, lights, points)
    maps = shadow_maps.depth_maps(model, tri, light_view, projection, near, far, size)
    cutoff = np.asarray(model.light_cutoff, dtype)[lights]
    shaded = ops.reference('spotlight_shading')(
        position, surface.normal, view, valid, surface.rgb, surface.specular, surface.shininess,
        light_xpos=np.asarray(data.light_xpos, dtype)[:, lights],
        light_xdir=np.asarray(data.light_xdir, dtype)[:, lights],
        light_diffuse=np.asarray(model.light_diffuse, dtype)[lights],
        light_specular=np.asarray(model.light_specular, dtype)[lights], inner_angle=cutoff, outer_angle=cutoff,
        light_matrix=(projection @ light_view).astype(dtype), depth=maps, bias=dtype.type(bias))
    visibility = visibility.copy()
    visibility[..., lights] = 0
    return visibility, shaded.rgb
