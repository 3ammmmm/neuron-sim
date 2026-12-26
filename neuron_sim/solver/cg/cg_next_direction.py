# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis. resident column tiles.
"""Hager–Zhang CG update in the caller's solver instruction stream."""

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.core.solver_common import kernel as _solver
from neuron_sim.primitives import prim_recip, prim_rsqrt

OPERATOR = Operator(
    name="cg_next_direction",
    summary="Hager-Zhang CG coefficient and next direction emitted into the caller's instruction stream.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _dot(cx, left, right):
    products = cx.binary('mul', left, right)
    total = _solver._sum(cx, products)
    cx.release(products)
    return total


def _norm(cx, vector):
    square = _dot(cx, vector, vector)
    nonzero_finite = cx.binary('ge', square, 2.**-149)
    finite = cx.binary('lt', square, float('inf'))
    cx.issue('mul', nonzero_finite, nonzero_finite, finite)
    cx.release(finite)
    safe = cx.select(nonzero_finite, square, 1.)
    cx.release(nonzero_finite)
    inverse = prim_rsqrt.emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', square, square, inverse)
    cx.release(inverse)
    return square


def _exact_seed(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, grad, gradold, Mgrad, Mgradold, search):
    """Borrow five (nv, 1) columns; return owned (beta, direction). Lower with _solver.execute_ops."""
    if grad.shape[1] != 1 or any(tile.shape != grad.shape for tile in (gradold, Mgrad, Mgradold, search)):
        raise ValueError('CG update requires five matching column tiles')
    if not grad.shape[0]:
        beta = cx.temp(1, 1)
        cx.issue('fill', beta, beta, 0.)
        return beta, cx.temp(0, 1)

    delta = cx.binary('sub', grad, gradold)
    dy = _dot(cx, search, delta)
    keep = cx.binary('ge', dy, 1e-15)
    safe = cx.select(keep, dy, 1.)
    cx.release(dy)
    inverse = prim_recip.emit_recip(cx, safe, seed=_exact_seed, steps=0)
    cx.release(safe)
    pre_delta = cx.binary('sub', Mgrad, Mgradold)
    curvature = _dot(cx, delta, pre_delta)
    cx.release(pre_delta)
    raw = _dot(cx, delta, Mgrad)
    cx.release(delta)
    projection = _dot(cx, search, grad)
    cx.issue('mul', curvature, curvature, inverse)
    cx.issue('scale', curvature, curvature, 2.)
    cx.issue('mul', curvature, curvature, projection)
    cx.release(projection)
    cx.issue('sub', raw, raw, curvature)
    cx.release(curvature)
    cx.issue('mul', raw, raw, inverse)
    cx.release(inverse)

    grad_norm = _norm(cx, grad)
    small = cx.binary('lt', grad_norm, 0.01)
    scale = cx.select(small, grad_norm, 0.01)
    cx.release(small)
    cx.release(grad_norm)
    length = _norm(cx, search)
    cx.issue('mul', scale, scale, length)
    cx.release(length)
    valid = cx.binary('ge', scale, 1e-15)
    denominator = cx.select(valid, scale, 1e-15)
    cx.release(valid)
    cx.release(scale)
    bound = prim_recip.emit_recip(cx, denominator, seed=_exact_seed, steps=0)
    cx.release(denominator)
    cx.issue('neg', bound, bound)
    truncate = cx.binary('greater', bound, raw)
    cx.issue('copy_if', raw, bound, truncate)
    cx.release(bound)
    cx.release(truncate)
    beta = cx.select(keep, raw, 0.)
    cx.release(raw)
    cx.release(keep)
    direction = cx.binary('mul_rows', search, beta)
    cx.issue('sub', direction, direction, Mgrad)
    return beta, direction
