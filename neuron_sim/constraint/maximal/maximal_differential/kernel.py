"""One accumulated differential projection on resident maximal body state."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_differential',
                  ('xquat', 'omega', 'inv_inertia', 'local_axis', 'ratio', 'max_torque', 'dt', 'valid', 'impulse'),
                  ('speed', 'velocity_error', 'response', 'budget', 'impulse', 'delta', 'axis_impulse', 'omega',
                   'residual', 'no_response'))


def _measure(cx, pairs, axis, ratio, omega):
    speed = cx.temp(1, 3)
    for shaft, (base, tip) in enumerate(pairs):
        relative = cx.binary('sub', omega.rows(tip, 1), omega.rows(base, 1))
        projected = _math.emit_dot3(cx, axis.rows(shaft, 1), relative)
        cx.issue('copy', speed.cols(shaft), projected)
        cx.release(relative)
        cx.release(projected)
    return speed, _math.emit_dot3(cx, ratio, speed)


def _response(cx, pairs, axis, ratio, inverse):
    row = cx.temp(inverse.shape[0], 3)
    cx.issue('fill', row, row, 0.)
    for shaft, (base, tip) in enumerate(pairs):
        torque = cx.temp(1, 3)
        for col in range(3):
            cx.issue('mul', torque.cols(col), ratio.cols(shaft), axis.rows(shaft, 1).cols(col))
        cx.issue('sub', row.rows(base, 1), row.rows(base, 1), torque)
        cx.issue('add', row.rows(tip, 1), row.rows(tip, 1), torque)
        cx.release(torque)
    spin = _math.emit_mat_vec(cx, inverse, row)
    terms = _math.emit_dot3(cx, row, spin)
    cx.release(row)
    response = cx.binary('copy', terms.rows(0, 1))
    for body in range(1, terms.shape[0]):
        cx.issue('add', response, response, terms.rows(body, 1))
    cx.release(terms)
    return response, spin


def _project(cx, error, response, max_torque, dt, valid, impulse):
    limit = cx.binary('mul', max_torque, dt)
    budget = cx.select(valid, limit, 0.)
    cx.release(limit)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    solve = cx.select(valid, positive, 0.)
    cx.release(positive)
    disabled = cx.temp(1, 1, nl.int32)
    cx.issue('lt', disabled, solve, 1.)
    previous = cx.select(solve, impulse, 0.)
    safe = cx.select(solve, response, 1.)
    quotient = emit_div(cx, error, safe, seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    cx.release(safe)
    total = cx.binary('sub', previous, quotient)
    cx.release(quotient)
    lower = cx.binary('neg', budget)
    for bound, left, right in ((lower, lower, total), (budget, total, budget)):
        outside = cx.binary('greater', left, right)
        cx.issue('copy_if', total, bound, outside)
        cx.release(outside)
    cx.issue('copy_if', total, zero, disabled)
    for tile in (lower, zero, solve):
        cx.release(tile)
    delta = cx.binary('sub', total, previous)
    cx.release(previous)
    return budget, total, delta, disabled


def emit(cx, pairs, xquat, omega, inv_inertia, local_axis, ratio, max_torque, dt, valid, impulse):
    """Borrow input tiles; return owned tiles in BINDING.writes order."""
    bases = _conv.gather_static(cx, xquat, [base for base, _ in pairs])
    axis = _math.emit_rotate(cx, local_axis, bases)
    cx.release(bases)
    speed, error = _measure(cx, pairs, axis, ratio, omega)
    response, spin = _response(cx, pairs, axis, ratio, inv_inertia)
    budget, total, delta, disabled = _project(cx, error, response, max_torque, dt, valid, impulse)
    applied = cx.temp(1, 3)
    for col in range(3):
        cx.issue('mul', applied.cols(col), ratio.cols(col), delta)
        cx.issue('mul_rows', spin.cols(col), spin.cols(col), delta)
    changed = cx.binary('mask_bits', spin, 0x7fffffff)
    candidate = cx.binary('add', omega, spin)
    updated = cx.select(changed, candidate, omega)
    for tile in (changed, candidate, spin):
        cx.release(tile)
    final_speed, residual = _measure(cx, pairs, axis, ratio, updated)
    cx.release(final_speed)
    cx.release(axis)
    return speed, error, response, budget, total, delta, applied, updated, residual, disabled


def build(m=None, G=1, *, body_id, nbody=None):
    """Specialize the three endpoint pairs, never the axes or response."""
    if nbody is None:
        nbody = m.nbody
    indices = np.asarray(body_id)
    if indices.shape != (3, 2) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError('expected three pairs of integer body indices')
    pairs = tuple((int(base), int(tip)) for base, tip in indices)
    if any(base == tip or min(base, tip) < 0 or max(base, tip) >= nbody for base, tip in pairs):
        raise ValueError('expected distinct in-range bodies per shaft')
    if m is not None:
        return m.cache((__name__, G, nbody, pairs), lambda: build(G=G, body_id=pairs, nbody=nbody))
    cx = _conv.Context(G)
    inputs = (cx.temp(nbody, 4), cx.temp(nbody, 3), cx.temp(nbody, 9), cx.temp(3, 3), cx.temp(1, 3),
              cx.temp(1, 1), cx.temp(1, 1), cx.temp(1, 1, nl.int32), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, pairs, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xquat, omega, inv_inertia, local_axis, ratio, max_torque, dt, valid, impulse):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((xquat, omega, inv_inertia, local_axis, ratio, max_torque, dt, valid, impulse)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            results.append(dest)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 7 + (np.int32, np.float32))
