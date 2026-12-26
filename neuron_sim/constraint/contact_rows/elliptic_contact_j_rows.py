# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: resident row projection; batched environments and condim groups.
"""Single-contact elliptic frame projection, on the caller's resident tiles."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="elliptic_contact_j_rows",
    summary="Single-contact elliptic frame projection on the caller's resident tiles.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
    pattern="emitter",
)


def emit(cx, frame, jacp, jacr, dim, *, dest=None):
    """Project second-minus-first point Jacobians in the matching contact frame.

    After [128,G], frame is [3,3] (directions by xyz) and both Jacobians
    are [nv,3]. Return [dim*nv,1] in efc_J row order. The caller owns any
    newly allocated result, or can pass a disjoint slice of its row buffer.
    """
    nv, width = jacp.shape
    if dim not in (3, 4, 6) or frame.shape != (3, 3) or width != 3 or jacr.shape != jacp.shape:
        raise ValueError('expected an elliptic frame and two matching xyz Jacobians')
    if dest is None:
        dest = cx.temp(dim * nv, 1)
    elif dest.shape != (dim * nv, 1):
        raise ValueError('expected dim rows of nv coefficients')
    if nv:
        products = cx.temp(nv, 3)
        for row in range(dim):
            cx.issue('mul_rows', products, jacp if row < 3 else jacr, frame.rows(row % 3, 1))
            cx.issue('sum_cols', dest.rows(row * nv, nv), products)
        cx.release(products)
    return dest
