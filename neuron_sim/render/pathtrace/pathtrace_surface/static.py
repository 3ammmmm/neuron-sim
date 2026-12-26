"""Bindings and the result type of the path tracer's surface stage: what a ray finds where it hits a geom.

Inputs per ray (every array has the leading shape ``(nenv, nray)``):

- ``geomid``: the id of the geom hit, -1 for a miss.
- ``uv (..., 2)``: the raw texture coordinates of the hit (planes: local x and y; meshes: interpolated corners).
- ``normal (..., 3)``: the unit geometric normal of the hit.
- ``shading (..., 3)``: the unit shading normal of the hit, on the side of ``normal``.
- ``tangent (..., 4)``: columns 0..2 the unit tangent of the hit (planes: the geom x axis; textured meshes: along
  increasing u), 0 where there is none; column 3 the texture handedness ``w`` (-1 on mirrored texture
  coordinates of a mesh face, +1 elsewhere). Normal maps use the bitangent ``w (N x T)``. The host entries also
  accept a width-3 tangent, read as ``w = +1``.
- ``wo (..., 3)``: the unit direction toward the previous path vertex (away from the surface).

``BINDING`` gives the surface: the material row with its textures applied, the emitted radiance, the light
index of an emissive geom, the shading normal with its normal map applied and the textured base colour (the
albedo). ``CUTOUT`` gives whether an alpha cutout lets the ray pass through the hit.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_surface', ('geomid', 'uv', 'normal', 'shading', 'tangent', 'wo'),
                  ('material', 'emitted', 'light', 'shading_out', 'albedo'))
CUTOUT = Binding('pathtrace_cutout', ('geomid', 'uv'), ('cut',))


class Surface(NamedTuple):
    """The surface of every hit of a ``(nenv, nray)`` batch; zero (``light`` -1) on lanes without a hit.

    material  (..., 9) the material row in the ``MATERIAL`` column order of ``pathtrace_scene``, with the base
              colour, roughness and metallic textures applied.
    emitted   (..., 3) emitted radiance: the geom emission times its emission texture.
    light     (...) int32 light index of a sampled emissive geom (``Lights.geom_light``), -1 otherwise.
    shading   (..., 3) unit shading normal with the normal map applied, on the side of the geometric normal.
    albedo    (..., 3) the textured base colour.
    """

    material: np.ndarray
    emitted: np.ndarray
    light: np.ndarray
    shading: np.ndarray
    albedo: np.ndarray
