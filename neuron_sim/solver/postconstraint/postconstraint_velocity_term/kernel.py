# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched local DoF sum.
"""Resident NKI tiles for the local velocity product of mj_rnePostConstraint."""

from neuron_sim.runtime.conv import scatter_add_static


def emit(cx, model, cdof_dot, qvel):
    """Borrow the motion tiles and return a caller-owned (nbody, 6) tile."""
    local = cx.temp(model.nbody, 6)
    cx.issue('fill', local, local, 0.)
    if model.nv:
        product = cx.temp(model.nv, 6)
        for axis in range(6):
            cx.issue('mul', product.cols(axis), cdof_dot.cols(axis), qvel)
        scatter_add_static(cx, local, model.dof_bodyid, product)
        cx.release(product)
    return local
