# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched point indexing.
"""Read the actual path recorded by mj_tendon."""


def tendon_path_slice(ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, env, tendon):
    """Copy the ordered object IDs (count,) and world positions (count, 3) for one path."""
    start = ten_wrapadr[env, tendon]
    stop = start + ten_wrapnum[env, tendon]
    return (wrap_obj[env].reshape(-1)[start:stop].copy(),
            wrap_xpos[env].reshape(-1, 3)[start:stop].copy())
