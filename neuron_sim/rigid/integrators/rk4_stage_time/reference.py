# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: C -> batched NumPy.
"""Times read by the four derivative evaluations in mj_RungeKutta."""


def rk4_stage_time(time, timestep, stage: int):
    """Return stage 0..3 time from per-environment step starts, not the previous stage."""
    if stage not in (0, 1, 2, 3):
        raise ValueError("RK4 stage must be 0, 1, 2 or 3")
    weight = (0.0, 0.5, 0.5, 1.0)[stage]
    return time + weight * time.dtype.type(timestep)
