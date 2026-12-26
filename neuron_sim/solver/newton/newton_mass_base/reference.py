# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: expand raw M into a fresh dense batch.
"""Raw mass contribution to the Newton Hessian."""

from neuron_sim.primitives.support.reference import full_m
from neuron_sim.types import Data, Model


def mass_base(m: Model, d: Data):
    """Return writable (nenv, nv, nv) matrices for adding row curvature."""
    return full_m(m, d)
