"""Route supplied height-field/convex contacts without compacting prism slots."""

import numpy as np

from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.primitives.vector_math.reference import make_frame


def route(layout, pair, records, cand_dist, cand_pos, cand_frame):
    """Write one layout pair's (valid, dist, pos, normal) tuple from contacts."""
    if not 0 <= pair < layout.npair or layout.families[layout.pair_family[pair]].name != 'hfield_convex':
        raise ValueError('expected a height-field/convex pair index')
    key = (*sorted(layout.pair_geom[pair]), layout.pair_dim[pair])
    for entry in layout.candidates[key]:
        if entry[0] == pair:
            _, start, width = entry
            break
    else:
        raise ValueError('pair has no candidate interval')

    valid, dist, pos, normal = records
    shape = (cand_dist.shape[0], width)
    if valid.shape != shape or dist.shape != shape or pos.shape != (*shape, 3) or normal.shape != pos.shape:
        raise ValueError('expected one record per environment and reserved prism')
    env, prism = np.nonzero(valid)
    return scatter(cand_dist, cand_pos, cand_frame, [(start, width)], env, np.zeros_like(prism), prism,
                   dist[env, prism], pos[env, prism], make_frame(normal[env, prism]))
