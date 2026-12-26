"""Resident, cold-start velocity PGS for dynamic tendon rows."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding

BINDING = Binding('pgs_tendon_rows',
                  ('ten_length', 'ten_J', 'qvel', 'inv_mass', 'tendon_range', 'margin', 'gain', 'impulse',
                   'coupling', 'target'),
                  ('active', 'impulse', 'qvel', 'efc_vel', 'residual'))


def _dot(cx, dst, left, right):
    product = cx.binary('mul', left, right)
    cx.issue('sum_cols', dst, product)
    cx.release(product)


def _assemble(cx, length, arms, mass, bounds, margin, coupling, target):
    ntendon, nv = arms.shape
    neq = coupling.shape[0] if coupling is not None else 0
    rows = neq + 2 * ntendon
    jac = cx.temp(rows, nv)
    response = cx.temp(rows, nv)
    gap = cx.temp(1, rows)
    diagonal = cx.temp(1, rows)
    for row in range(neq):
        weights = coupling.rows(row, 1)
        offset = gap.cols(row)
        _dot(cx, offset, weights, length)
        cx.issue('sub', offset, offset, target.cols(row))
        for col in range(nv):
            _math._products(cx, jac.rows(row, 1).cols(col), (
                (weights.cols(index), arms.rows(index, 1).cols(col)) for index in range(ntendon)))

    for index in range(ntendon):
        lower = neq + 2 * index
        limits = bounds.rows(index, 1)
        cx.issue('sub', gap.cols(lower), length.cols(index), limits.cols(0))
        cx.issue('sub', gap.cols(lower + 1), limits.cols(1), length.cols(index))
        cx.issue('sub', gap.cols(lower, 2), gap.cols(lower, 2), margin.rows(index, 1))
        cx.issue('copy', jac.rows(lower, 1), arms.rows(index, 1))
        cx.issue('neg', jac.rows(lower + 1, 1), arms.rows(index, 1))

    for row in range(rows):
        direction = response.rows(row, 1)
        if row >= neq and (row - neq) % 2:
            cx.issue('neg', direction, response.rows(row - 1, 1))
            cx.issue('copy', diagonal.cols(row), diagonal.cols(row - 1))
        else:
            axis = jac.rows(row, 1)
            products = cx.binary('mul_rows', mass, axis)
            for col in range(nv):
                cx.issue('sum_cols', direction.cols(col), products.rows(col, 1))
            cx.release(products)
            _dot(cx, diagonal.cols(row), axis, direction)
    zero = cx.binary('fill', diagonal, 0.)
    live = cx.binary('greater', diagonal, zero)
    cx.release(zero)
    stops = live.cols(neq, 2 * ntendon)
    inside = cx.binary('lt', gap.cols(neq, 2 * ntendon), 0.)
    cx.issue('mul', stops, stops, inside)
    cx.release(inside)
    return jac, response, gap, diagonal, live


def emit(cx, length, arms, qvel, mass, bounds, margin, gain, impulse, coupling, target, iterations):
    """Reuse the impulse workspace from zero; borrow all other frame tiles."""
    jac, response, gap, diagonal, live = _assemble(cx, length, arms, mass, bounds, margin, coupling, target)
    rows = jac.shape[0]
    neq = rows - 2 * arms.shape[0]
    masked = cx.select(live, gap, 0.)
    cx.release(gap)
    bias = _math._scale(cx, gain, masked)
    cx.release(masked)
    cx.issue('fill', impulse, impulse, 0.)
    velocity = cx.binary('copy', qvel)
    if iterations:
        inverse = emit_recip_or(cx, diagonal, live, 0., seed=_vector_recip, steps=0)
        speed = cx.temp(1, 1)
        for _ in range(iterations):
            for row in range(rows):
                old = impulse.cols(row)
                _dot(cx, speed, jac.rows(row, 1), velocity)
                cx.issue('add', speed, speed, bias.cols(row))
                cx.issue('mul', speed, speed, inverse.cols(row))
                cx.issue('sub', speed, old, speed)
                candidate = cx.select(live.cols(row), speed, 0.)
                if row >= neq:
                    negative = cx.binary('lt', candidate, 0.)
                    cx.issue('fill', speed, speed, 0.)
                    cx.issue('copy_if', candidate, speed, negative)
                    cx.release(negative)
                cx.issue('sub', speed, candidate, old)
                cx.issue('copy', old, candidate)
                cx.release(candidate)
                updated = _math.emit_scale_add(cx, velocity, speed, response.rows(row, 1))
                cx.release(velocity)
                velocity = updated
        cx.release(speed)
        cx.release(inverse)
    cx.release(diagonal)
    cx.release(response)
    speeds = cx.temp(1, rows)
    for row in range(rows):
        _dot(cx, speeds.cols(row), jac.rows(row, 1), velocity)
    cx.release(jac)
    efc_vel = cx.select(live, speeds, 0.)
    cx.release(speeds)
    cx.issue('add', bias, efc_vel, bias)
    active = cx.temp(1, rows, nl.int32)
    cx.issue('copy', active, live)
    cx.release(live)
    return active, impulse, velocity, efc_vel, bias


def build(m=None, G=1, *, ntendon, nv, neq, iterations):
    """Specialize dimensions and sweep budget, not the current frame."""
    sizes = ntendon, nv, neq, iterations
    if any(type(size) is not int for size in sizes) or min(ntendon, nv) < 1 or min(neq, iterations) < 0:
        raise ValueError('expected positive ntendon/nv and nonnegative neq/iterations')
    if m is not None:
        return m.cache((__name__, G, *sizes),
                       lambda: build(G=G, ntendon=ntendon, nv=nv, neq=neq, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(1, ntendon), cx.temp(ntendon, nv), cx.temp(1, nv), cx.temp(nv, nv),
              cx.temp(ntendon, 2), cx.temp(ntendon, 2), cx.temp(1, 1), cx.temp(1, neq + 2 * ntendon))
    equalities = (cx.temp(neq, ntendon), cx.temp(1, neq)) if neq else (None, None)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, *equalities, iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = BINDING.reads if neq else BINDING.reads[:-2]
    cx.instructions['DMA'] += len(names) + len(outputs)

    def launch(sources):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    @nki.jit
    def coupled(length, arms, qvel, mass, bounds, margin, gain, impulse, coupling, target):
        return launch((length, arms, qvel, mass, bounds, margin, gain, impulse, coupling, target))

    @nki.jit
    def stops(length, arms, qvel, mass, bounds, margin, gain, impulse):
        return launch((length, arms, qvel, mass, bounds, margin, gain, impulse))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        coupled if neq else stops, shapes[:len(names)], input_names=names)
