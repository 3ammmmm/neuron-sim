"""Fixed-sweep compliant joint rows on resident shared velocities."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pgs_compliant_joint',
                  ('cvel', 'efc_J', 'response', 'efc_pos', 'stiffness', 'damping', 'efc_active', 'timestep'),
                  ('impulse', 'round_delta', 'cvel'))


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _dot(cx, dest, left, right):
    products = cx.binary('mul', left, right)
    cx.issue('sum_cols', dest, products)
    cx.release(products)


def _assemble(cx, jac, response, position, stiffness, damping, active, step):
    diagonal = cx.temp(*position.shape)
    _dot(cx, diagonal, jac, response)
    impedance = cx.binary('mul_rows', stiffness, step)
    cx.issue('add', impedance, impedance, damping)
    zero = cx.binary('fill', position, 0.)
    positive = cx.binary('greater', diagonal, zero)
    live = cx.select(active, positive, 0.)
    cx.issue('greater', positive, impedance, zero)
    cx.issue('mul', live, live, positive)
    cx.release(positive)
    cx.release(zero)
    safe = cx.select(live, impedance, 1.)
    cx.release(impedance)
    bias = emit_recip(cx, safe, seed=_vector_recip, steps=0)
    numerator = cx.binary('mul', stiffness, position)
    cx.issue('mul', bias, bias, numerator)
    cx.release(numerator)
    cx.issue('mul_rows', safe, safe, step)
    regularizer = emit_recip(cx, safe, seed=_vector_recip, steps=0)
    cx.release(safe)
    cx.issue('add', diagonal, diagonal, regularizer)
    denominator = cx.select(live, diagonal, 1.)
    cx.release(diagonal)
    inverse = emit_recip(cx, denominator, seed=_vector_recip, steps=0)
    cx.release(denominator)
    return live, bias, regularizer, inverse


def emit(cx, cvel, efc_J, response, efc_pos, stiffness, damping, efc_active, timestep, iterations):
    """Borrow input tiles and commit each rounded impulse difference before the next row."""
    velocity = cx.binary('copy', cvel)
    impulse = cx.binary('fill', efc_pos, 0.)
    rows = efc_pos.shape[0]
    history = cx.temp(iterations, rows)
    if not iterations:
        return impulse, history, velocity
    live, bias, regularizer, inverse = _assemble(cx, efc_J, response, efc_pos, stiffness, damping,
                                                efc_active, timestep)
    applied = cx.binary('fill', response, 0.)
    cx.ops.append(('mask_rows', applied.ref(), response.ref(), live.ref()))
    cx.instructions['Vector'] += 1
    residual = cx.temp(1, 1)
    change = cx.temp(*velocity.shape)
    for sweep in range(iterations):
        for row in range(rows):
            old = impulse.rows(row, 1)
            delta = history.rows(sweep, 1).cols(row)
            _dot(cx, residual, efc_J.rows(row, 1), velocity)
            cx.issue('add', residual, residual, bias.rows(row, 1))
            cx.issue('mul', delta, regularizer.rows(row, 1), old)
            cx.issue('add', residual, residual, delta)
            cx.issue('mul', residual, residual, inverse.rows(row, 1))
            cx.issue('sub', residual, old, residual)
            new = cx.select(live.rows(row, 1), residual, 0.)
            cx.issue('sub', delta, new, old)
            cx.issue('copy', old, new)
            cx.release(new)
            cx.ops.append(('scale_row', change.ref(), applied.rows(row, 1).ref(), delta.ref()))
            cx.instructions['Vector'] += 1
            cx.issue('add', velocity, velocity, change)
    for tile in (live, bias, regularizer, inverse, applied, residual, change):
        cx.release(tile)
    return impulse, history, velocity


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind in ('mask_rows', 'scale_row'):
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            factor = _conv._view(slots, right)
            if kind == 'mask_rows':
                predicate = factor.view(nl.uint32).broadcast(3, dst.shape[3])
                nisa.tensor_copy_predicated(dst=dst, src=source, predicate=predicate)
            else:
                nisa.tensor_tensor(dst=dst, data1=source, data2=factor.broadcast(3, dst.shape[3]),
                                   op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m=None, G=1, *, rows, bodies, iterations):
    """Specialize only dimensions and sweep count. Supply one positive timestep per environment."""
    if any(type(size) is not int or size < 1 for size in (rows, bodies)):
        raise ValueError('expected positive row and body counts')
    if type(iterations) is not int or iterations < 0:
        raise ValueError('expected a nonnegative iteration count')
    if m is not None:
        return m.cache((__name__, G, rows, bodies, iterations),
                       lambda: build(G=G, rows=rows, bodies=bodies, iterations=iterations))
    cx = _conv.Context(G)
    width = bodies * 6
    inputs = (cx.temp(1, width), cx.temp(rows, width), cx.temp(rows, width),
              *(cx.temp(rows, 1) for _ in range(3)), cx.temp(rows, 1, nl.int32), cx.temp(1, 1))
    results = emit(cx, *inputs, iterations)
    outputs = tuple(tile.slot for tile in results if all(tile.shape))
    names = BINDING.writes if iterations else ('impulse', 'cvel')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, efc_J, response, efc_pos, stiffness, damping, efc_active, timestep):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, efc_J, response, efc_pos, stiffness, damping, efc_active, timestep)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        fields = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            fields.append(out)
        return tuple(fields)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], (np.float32,) * 6 + (np.int32, np.float32), output_names=names)
