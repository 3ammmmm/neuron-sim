"""Binding and result of the mesh bounds stage of the path tracer.

The stage maps every ray into the frame of every visible mesh geom and runs two slab tests there: first against
the bounding box of the whole mesh (level 1), then against the box of each tile of ``TILE`` faces of that mesh
(level 2, only where level 1 passed). A ray keeps a tile as a candidate when its segment ``[0, t_max)`` enters the
tile box. The result is a flat list of candidate rows, one per (environment, ray, instance tile) pair, so its size
follows the number of candidates and never the product of rays and tiles. The triangle stage then tests only the
faces of the candidate tiles.
"""

from typing import NamedTuple

import numpy as np

from neuron_sim.types import Binding

BINDING = Binding('pathtrace_mesh_bounds', ('geom_xpos', 'geom_xmat', 'ray_pnt', 'ray_vec', 't_max'),
                  ('env', 'ray', 'tile', 'entry', 'local_pnt', 'local_vec'))


class MeshBounds(NamedTuple):
    """Candidate mesh tiles of a ray batch, one row per (environment, ray, instance tile) candidate.

    env        (n,) int32 environment of the row.
    ray        (n,) int32 ray of the row in its environment.
    tile       (n,) int32 instance tile index (into ``scene.tile_instance`` and ``scene.tile_table``).
    entry      (n,) distance at which the ray enters the tile box (0 when it starts inside), below ``t_max``.
    local_pnt  (n, 3) ray origin in the frame of the tile's mesh geom, ``R^T (p - c)``.
    local_vec  (n, 3) ray direction in that frame, ``R^T v``.

    Rows are sorted by ``(env, ray, entry, tile)``: the rows of one ray are consecutive, front to back, and equal
    entries go to the smaller tile. Invalid lanes have no rows. ``entry``, ``local_pnt`` and ``local_vec`` have the
    float dtype of the inputs.
    """

    env: np.ndarray
    ray: np.ndarray
    tile: np.ndarray
    entry: np.ndarray
    local_pnt: np.ndarray
    local_vec: np.ndarray
