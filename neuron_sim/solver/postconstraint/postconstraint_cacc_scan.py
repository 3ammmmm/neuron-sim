# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Forward cacc scan from MuJoCo mj_rnePostConstraint, adapted to NKI."""

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.conv import for_levels_down

OPERATOR = Operator(
    name="postconstraint_cacc_scan",
    summary="Forward scan that adds each body's local acceleration to its parent's, starting from the world.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def emit(cx, model, world, local):
    """Borrow resident world and per-body contributions; return caller-owned cacc."""
    if world.shape != (1, 6) or local.shape != (model.nbody, 6):
        raise ValueError('expected a world six-vector and one local six-vector per body')
    result = cx.temp(model.nbody, 6)
    cx.issue('copy', result.rows(0, 1), world)
    levels = for_levels_down(model)
    next(levels)
    for children in levels:
        parents = model.body_parentid[children]
        start = 0
        while start < len(children):
            stop = start + 1
            while (stop < len(children) and children[stop] == children[stop - 1] + 1
                   and parents[stop] == parents[stop - 1] + 1):
                stop += 1
            child, parent, count = int(children[start]), int(parents[start]), stop - start
            cx.issue('add', result.rows(child, count), result.rows(parent, count), local.rows(child, count))
            start = stop
    return result
