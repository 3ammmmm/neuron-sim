"""Binding and result of the candidate triangle test of the path tracer.

One row is one candidate pair: a ray in the frame of a mesh geom and one tile of that mesh (``TILE`` faces whose
ray/triangle coefficient columns form one tile table of the scene). The row gives the nearest face of the tile
the ray hits.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_triangle_hit', ('table', 'local_pnt', 'local_vec', 't_max'), ('t', 'face', 'bary'))


class TriangleHit(NamedTuple):
    """Nearest triangle hit per candidate row.

    t     (n,) distance along the ray (the ray parameter for a unit direction); ``MISS`` on a miss.
    face  (n,) int32 global face index (``mesh_faceadr[mesh] + local face``); -1 on a miss.
    bary  (n, 2) barycentric weights of the face corners 1 and 2 (corner 0 has ``1 - b1 - b2``); 0 on a miss.
    """

    t: np.ndarray
    face: np.ndarray
    bary: np.ndarray
