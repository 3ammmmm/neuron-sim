# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops.
"""Backward force pass of mj_rnePostConstraint."""

from neuron_sim.runtime.conv import for_levels_up


def emit(cx, model, net_force):
    """Borrow net_force and return a caller-owned (nbody, 6) cfrc_int tile."""
    if net_force.shape != (model.nbody, 6):
        raise ValueError('net_force must have one six-component wrench per body')
    result = cx.temp(model.nbody, 6)
    world = result.rows(0, 1)
    cx.issue('fill', world, world, 0.)
    if model.nbody > 1:
        cx.issue('copy', result.rows(1, model.nbody - 1), net_force.rows(1, model.nbody - 1))

    for children in for_levels_up(model):
        if children[0] == 0:
            break
        parents = model.body_parentid[children]
        end = len(children)
        while end:
            start = end - 1
            while (start and children[start] == children[start - 1] + 1
                   and parents[start] == parents[start - 1] + 1):
                start -= 1
            parent = result.rows(int(parents[start]), end - start)
            child = result.rows(int(children[start]), end - start)
            cx.issue('add', parent, parent, child)
            end = start
    return result
