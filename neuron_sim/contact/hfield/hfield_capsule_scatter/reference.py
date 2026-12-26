# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
# Changes: retain prism indices.
"""Route retained heightfield–capsule contacts to their reserved intervals."""

import numpy as np

from neuron_sim.contact.hfield import hfield_candidate_scatter as _hfield_candidate_scatter
from neuron_sim.contact.hfield.hfield_capsule_pair import Contacts


def scatter(cand_dist, cand_pos, cand_frame, intervals, records: Contacts):
    """Consume pair-local Contacts with a post-filter (environment, source prism) mask."""
    if records.valid.shape != (cand_dist.shape[0], len(intervals)):
        raise ValueError('expected one validity bit per environment and prism interval')
    env, prism = np.nonzero(records.valid)
    return _hfield_candidate_scatter.scatter(
        cand_dist, cand_pos, cand_frame, intervals, env, prism, np.zeros_like(prism),
        records.dist[env, prism], records.pos[env, prism], records.frame[env, prism],
    )
