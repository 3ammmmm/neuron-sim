# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""NKI expansion of the selected Jacobians, resident in the caller's Context."""


def emit(cx, normal, tangents, friction, *, dest=None):
    """After [128,G], inputs are [nv,1], [axes*nv,1], [axes,1].

    Return [2*axes*nv,1], positive then negative for each axis. The caller
    owns the result or supplies a disjoint destination view of that shape.
    """
    nv, width = normal.shape
    axes, coefficients = friction.shape
    if width != 1 or coefficients != 1 or tangents.shape != (axes * nv, 1):
        raise ValueError('expected one tangent Jacobian per friction coefficient')
    if dest is None:
        dest = cx.temp(2 * axes * nv, 1)
    elif dest.shape != (2 * axes * nv, 1):
        raise ValueError('expected two Jacobian rows per axis')
    if nv and axes:
        edge = cx.temp(nv, 1)
        for axis in range(axes):
            cx.issue('mul_rows', edge, tangents.rows(axis * nv, nv), friction.rows(axis, 1))
            cx.issue('add', dest.rows(2 * axis * nv, nv), normal, edge)
            cx.issue('sub', dest.rows((2 * axis + 1) * nv, nv), normal, edge)
        cx.release(edge)
    return dest
