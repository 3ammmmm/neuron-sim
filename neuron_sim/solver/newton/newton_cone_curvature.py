# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/solver.py (MuJoCo 4.1.0).
# Changes: project one cone directly into caller tiles.
"""Single elliptic contact contribution to the Newton matrix (excluding M)."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.newton.newton_limit_curvature import _outer
from neuron_sim.solver.newton.newton_limit_curvature import execute_ops as lower_outer
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="newton_cone_curvature",
    summary="Contribution of one elliptic contact to the Newton matrix, without the mass matrix.",
    reference=(),
    kernel=("build", "BINDING", "execute_ops", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_newton_cone_curvature', ('efc_active', 'efc_D', 'Jaref', 'fri', 'efc_J'), ('cone_curvature',))


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op == 'cone_norm':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                            op=nl.sqrt, engine=nisa.engine.gpsimd)
        else:
            lower_outer(slots, ((op, dest, left, right),), lower=lower)


def emit(cx, active, diagonal, residual, friction, jacobian):
    """Borrow one contact's rows; fri=(mu, sliding/rolling friction...). Return owned JᵀHJ."""
    dim = jacobian.shape[0]
    if dim not in (3, 4, 6) or any(tile.shape != (dim, 1) for tile in (active, diagonal, residual, friction)):
        raise ValueError('expected one elliptic contact in row order')
    mu = friction.rows(0, 1)
    masked = cx.select(active, residual, 0.)
    scaled = cx.binary('mul', masked, friction)
    cx.release(masked)
    normal = scaled.rows(0, 1)
    tangents = [scaled.rows(index, 1) for index in range(1, dim)]
    norm2 = cx.binary('mul', tangents[0], tangents[0])
    for tangent in tangents[1:]:
        square = cx.binary('mul', tangent, tangent)
        cx.issue('add', norm2, norm2, square)
        cx.release(square)
    zero_norm = cx.binary('le', norm2, 0.)
    one = cx.binary('fill', norm2, 1.)
    safe = cx.select(zero_norm, one, norm2)
    zero = cx.binary('fill', norm2, 0.)
    norm = cx.temp(1, 1)
    cx.ops.append(('cone_norm', norm.ref(), safe.ref(), None))
    cx.instructions['GpSimd'] += 1
    inv_norm = emit_recip(cx, norm)
    cx.issue('copy_if', norm, zero, zero_norm)
    cx.release(norm2)
    cx.release(safe)
    mu_normal = cx.binary('mul', mu, normal)
    lower = cx.binary('add', mu_normal, norm)
    bottom = cx.binary('le', lower, 0.)
    negative = cx.binary('lt', normal, 0.)
    cx.issue('mul', bottom, bottom, negative)
    cx.release(negative)
    upper = cx.binary('mul', mu, norm)
    middle = cx.binary('greater', upper, normal)
    cx.issue('copy_if', middle, zero, bottom)
    for tile in (upper, lower, norm, zero_norm, zero):
        cx.release(tile)

    mu2 = cx.binary('mul', mu, mu)
    denom = cx.binary('offset', mu2, 1.)
    cx.issue('mul', denom, denom, mu2)
    floor = cx.binary('fill', one, 1e-15)
    tiny = cx.binary('lt', denom, 1e-15)
    cx.issue('copy_if', denom, floor, tiny)
    inverse = emit_recip(cx, denom)
    live_diag = cx.select(active, diagonal, 0.)
    weight = cx.select(middle, live_diag.rows(0, 1), 0.)
    cx.issue('mul', weight, weight, inverse)
    for tile in (denom, floor, tiny, inverse, middle):
        cx.release(tile)
    ratio = cx.binary('mul', mu_normal, inv_norm)
    transverse = cx.binary('sub', mu2, ratio)
    units = [cx.binary('mul', tangent, inv_norm) for tangent in tangents]
    for tile in (mu_normal, inv_norm, scaled, mu2):
        cx.release(tile)

    for row in range(dim):
        for col in range(dim):
            if row == col == 0:
                coeff = cx.binary('copy', one)
            elif row == 0 or col == 0:
                coeff = cx.binary('mul', mu, units[max(row, col)-1])
                cx.issue('neg', coeff, coeff)
            else:
                coeff = cx.binary('mul', units[row-1], units[col-1])
                cx.issue('mul', coeff, coeff, ratio)
                if row == col:
                    cx.issue('add', coeff, coeff, transverse)
            for factor in (weight, friction.rows(row, 1), friction.rows(col, 1)):
                cx.issue('mul', coeff, coeff, factor)
            if row == col:
                cx.issue('copy_if', coeff, live_diag.rows(row, 1), bottom)
            term = _outer(cx, coeff, jacobian.rows(col, 1))
            cx.release(coeff)
            if col == 0:
                weighted_row = term
            else:
                cx.issue('add', weighted_row, weighted_row, term)
                cx.release(term)
        product = _outer(cx, jacobian.rows(row, 1), weighted_row)
        cx.release(weighted_row)
        if row == 0:
            result = product
        else:
            cx.issue('add', result, result, product)
            cx.release(product)
    for tile in (one, live_diag, weight, ratio, transverse, bottom, *units):
        cx.release(tile)
    return result


def build(m, G=1, *, dim=3):
    return m.cache((__name__, G, dim), lambda: _build(m.nv, G, dim))


def _build(dofs, group, dim):
    cx = _conv.Context(group)
    fields = [cx.temp(dim, 1, nl.int32), *(cx.temp(dim, 1) for _ in range(3)), cx.temp(dim, dofs)]
    result = emit(cx, *fields).slot
    shapes, dtypes, ops, peak = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), cx.peak

    @nki.jit
    def kernel(active, diagonal, residual, friction, jacobian):
        assert peak <= nl.tile_size.sbuf_fmax_bytes
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((active, diagonal, residual, friction, jacobian)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    cx.instructions['DMA'] += len(fields) + 1
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        peak, kernel, shapes[:len(fields)], dtypes[:len(fields)])
