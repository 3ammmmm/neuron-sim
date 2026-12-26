# Copyright 2021 DeepMind Technologies Limited
# Copyright 2026 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_nonconvex.c, src/engine/engine_collision_convex.c,
# src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: batched subgrids; window slots and filtering.
"""Place pair-local height field–convex contacts in the shared candidate layout.

A pair with a whole-field row stores prism k in slot k of its interval. A pair with a window row evaluates
the prisms of the subgrid under the tight bounding box of the convex hull, stores them in window slots and
keeps at most 50 contacts per environment, deepest first and then farthest from those kept. A cone-carrier
row only leaves its slots inactive: narrowphase_cone writes them.
"""

import numpy as np

from neuron_sim.contact.hfield.narrowphase_hfield_convex.static import BINDING, CONE, tables
from neuron_sim.contact.core.contact_compact.reference import compact
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_convex_pair import contacts
from neuron_sim.contact.hfield.narrowphase_hfield_sphere.reference import _filter
from neuron_sim.primitives.vector_math.reference import make_frame

__all__ = ['BINDING', 'candidates', 'run']


def _window_contacts(data, hill, solid, field, hull, window):
    """Return (env, slot, dist, pos, frame) of the window contacts of one pair, slot local to the pair.

    The subgrid is the one of the tight bounding box of the hull vertices in the height-field frame, with
    zero margin. Window cell k = r * cols + c holds subgrid cell (first_row + r, first_col + c); triangle t of
    that cell goes to slot 2 * k + t.
    """
    origin, rotation = data.geom_xpos[:, hill], data.geom_xmat[:, hill]
    center, matrix = data.geom_xpos[:, solid], data.geom_xmat[:, solid]
    inverse = rotation.swapaxes(-1, -2)
    offset = (inverse @ (center - origin)[..., None])[..., 0]
    local = hull.vert @ (inverse @ matrix).swapaxes(-1, -2) + offset[:, None, :]
    lower, upper = local.min(axis=1), local.max(axis=1)

    size = field.hfield_size
    overlap = np.all(lower <= size[:3], axis=1) & np.all(upper >= -size[[0, 1, 3]], axis=1)
    half = size[:2]
    dims = np.asarray(field.hfield_data.shape[::-1], dtype=data.dtype) - 1
    first = np.maximum(0, np.floor((lower[:, :2] + half) / (2 * half) * dims))
    last = np.minimum(dims, np.ceil((upper[:, :2] + half) / (2 * half) * dims))
    line = first == last
    first -= line & (first > 0)
    last += line & (last < dims)

    offsets = np.indices(window).reshape(2, -1)[::-1].T
    env, cell = np.nonzero(overlap[:, None] & np.all(offsets < (last - first)[:, None], axis=2))
    col, row = (first[env].astype(np.intp) + offsets[cell]).T
    keys = row * (field.hfield_data.shape[1] - 1) + col
    env, cell, keys = np.repeat(env, 2), np.repeat(cell, 2), np.repeat(keys, 2)
    tri = np.tile(np.arange(2), len(env) // 2)
    prism, slot = 2 * keys + tri, 2 * cell + tri

    ids, column = np.unique(prism, return_inverse=True)
    hit, depth, point, normal = contacts(field, hull, origin, rotation, center, matrix, prisms=ids)
    shape = (data.nenv, 2 * len(offsets))
    valid = np.zeros(shape, bool)
    dist = np.zeros(shape, data.dtype)
    pos = np.zeros((*shape, 3), data.dtype)
    direction = np.zeros((*shape, 3), data.dtype)
    valid[env, slot] = hit[env, column]
    dist[env, slot], pos[env, slot], direction[env, slot] = depth[env, column], point[env, column], normal[env, column]
    _filter(valid, dist, pos)
    env, slot = np.nonzero(valid)
    return env, slot, dist[env, slot], pos[env, slot], make_frame(direction[env, slot])


def candidates(m, d):
    table = tables(m.cast(d.dtype))
    if table is None:
        return d
    _, intervals, rows = table
    empty = np.zeros(0, np.intp)
    sparse = [(empty, empty, empty, np.zeros(0, d.dtype), np.zeros((0, 3), d.dtype), np.zeros((0, 3, 3), d.dtype))]
    for pair, (hill, solid, field, hull, window) in enumerate(rows):
        if window == CONE:
            continue
        if window is not None:
            env, slot, dist, pos, frame = _window_contacts(d, hill, solid, field, hull, window)
            sparse.append((env, np.full_like(env, pair), slot, dist, pos, frame))
            continue
        valid, dist, pos, normal = contacts(field, hull, d.geom_xpos[:, hill], d.geom_xmat[:, hill],
                                            d.geom_xpos[:, solid], d.geom_xmat[:, solid])
        env, prism = np.nonzero(valid)
        sparse.append((env, np.full_like(env, pair), prism, dist[env, prism], pos[env, prism],
                       make_frame(normal[env, prism])))
    fields = scatter(d.cand_dist, d.cand_pos, d.cand_frame, intervals,
                     *(np.concatenate(parts) for parts in zip(*sparse, strict=True)))
    return d.replace(**fields)


def run(m, d):
    model = m.cast(d.dtype)
    result = candidates(model, d)
    if result is d:
        return d
    family, _, _ = tables(model)
    eligible = d.pair_hit.copy()
    eligible[:, family.pairs] = True
    return compact(model, result.replace(pair_hit=eligible)).replace(pair_hit=d.pair_hit)
