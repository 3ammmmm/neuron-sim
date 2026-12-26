"""Result of the path tracer's intersection: the nearest primitive or mesh hit of every ray."""

from typing import NamedTuple

import numpy as np


class Hit(NamedTuple):
    """Nearest hit per ray of a ``(nenv, nray)`` batch.

    t        (nenv, nray) distance along the ray (unit direction) to the nearest hit; ``MISS`` for a miss.
    geomid   (nenv, nray) int32 id of the geom hit; -1 for a miss.
    normal   (nenv, nray, 3) unit geometric normal in world space: the outward primitive normal, or the face
             normal of a mesh by its winding (``cross(v1 - v0, v2 - v0)``); 0 for a miss.
    shading  (nenv, nray, 3) unit shading normal in world space: for meshes the corner normals interpolated with
             the barycentric weights and turned to the side of ``normal``; for primitives equal to ``normal``.
    uv       (nenv, nray, 2) raw texture coordinates: planes give the local hit x and y in world units, meshes
             their interpolated corner texture coordinates (0 without them); 0 for other geoms and misses.
    face     (nenv, nray) int32 global mesh face index (``mesh_faceadr[mesh] + local face``); -1 for primitives
             and misses.
    tangent  (nenv, nray, 4) tangent in world space. Columns 0..2: the unit tangent, perpendicular to ``shading``
             (Gram-Schmidt): planes give their x axis, meshes the scene's face tangent (along increasing u)
             rotated by the geom pose; 0 for other geoms and faces without texture coordinates. Column 3: the
             handedness ``w`` of the texture coordinates, the face's ``w`` (-1 on mirrored texture coordinates)
             on mesh hits and +1 on every other hit; normal maps use the bitangent ``w (shading x T)``. All four
             columns are 0 for misses.
    """

    t: np.ndarray
    geomid: np.ndarray
    normal: np.ndarray
    shading: np.ndarray
    uv: np.ndarray
    face: np.ndarray
    tangent: np.ndarray
