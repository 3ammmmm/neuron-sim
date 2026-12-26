# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: batched projection; resident vector reduction.
"""Emit a single frictionless contact row on the caller's SBUF tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="normal_contact_row",
    summary="Emit one frictionless contact Jacobian row on the caller's SBUF tiles.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, jacp1, jacp2, normal, *, dest=None):
    """Project two [nv,3] tiles in geom order onto a supplied [1,3] normal.

    All shapes follow [128,G]. The caller owns the returned [nv,1] tile
    and may supply a disjoint destination view instead of allocating one.
    """
    nv, width = jacp1.shape
    if width != 3 or jacp2.shape != jacp1.shape or normal.shape != (1, 3):
        raise ValueError('expected matching point Jacobians and one xyz normal')
    if dest is None:
        dest = cx.temp(nv, 1)
    elif dest.shape != (nv, 1):
        raise ValueError('expected one coefficient per velocity coordinate')
    if nv:
        delta = cx.binary('sub', jacp2, jacp1)
        cx.issue('mul_rows', delta, delta, normal)
        cx.issue('sum_cols', dest, delta)
        cx.release(delta)
    return dest
