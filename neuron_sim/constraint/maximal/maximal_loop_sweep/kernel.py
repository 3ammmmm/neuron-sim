"""Static endpoint ownership and sequential maximal-coordinate equality sweeps."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_loop_sweep',
                  ('inv_mass', 'inv_inertia', 'velocity', 'jacobian', 'bias', 'compliance', 'active'),
                  ('impulse', 'velocity', 'residual'))


def _sum12(cx, products):
    """Match the reference's pairwise first eight terms and four-term tail."""
    pairs = [cx.binary('add', products.cols(axis), products.cols(axis + 1)) for axis in range(0, 8, 2)]
    total = pairs[0]
    cx.issue('add', total, total, pairs[1])
    cx.issue('add', pairs[2], pairs[2], pairs[3])
    cx.issue('add', total, total, pairs[2])
    for pair in pairs[1:]:
        cx.release(pair)
    for axis in range(8, 12):
        cx.issue('add', total, total, products.cols(axis))
    cx.release(products)
    return total


def _response(cx, ends, jac):
    response = cx.temp(*jac.shape)
    for end, bodies in enumerate(ends.T):
        mass = _conv.gather_static(cx, cx.fields['inv_mass'], bodies)
        inertia = _conv.gather_static(cx, cx.fields['inv_inertia'], bodies)
        offset = 6 * end
        for axis in range(3):
            cx.issue('mul', response.cols(offset + axis), mass, jac.cols(offset + axis))
            products = cx.binary('mul', inertia.cols(3 * axis, 3), jac.cols(offset + 3, 3))
            dest = response.cols(offset + 3 + axis)
            cx.issue('add', dest, products.cols(0), products.cols(1))
            cx.issue('add', dest, dest, products.cols(2))
            cx.release(products)
        cx.release(inertia)
        cx.release(mass)
    return response


def _error(cx, ends, velocity, jac, bias, compliance, impulse):
    products = cx.temp(*jac.shape)
    for row, bodies in enumerate(ends):
        for end, body in enumerate(bodies):
            dest = products.rows(row, 1).cols(6 * end, 6)
            cx.issue('mul', dest, jac.rows(row, 1).cols(6 * end, 6), velocity.rows(int(body), 1))
    result = _sum12(cx, products)
    cx.issue('add', result, result, bias)
    soft = cx.binary('mul', compliance, impulse)
    cx.issue('add', result, result, soft)
    cx.release(soft)
    return result


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, body_id, iterations):
    """Update the resident velocity in place, returning fresh impulse and residual tiles."""
    fields = cx.fields
    velocity, active = fields['velocity'], fields['active']
    impulse = cx.binary('fill', fields['bias'], 0.)
    bias = cx.select(active, fields['bias'], 0.)
    compliance = cx.select(active, fields['compliance'], 0.)
    jac = cx.binary('fill', fields['jacobian'], 0.)
    for axis in range(12):
        cx.issue('copy_if', jac.cols(axis), fields['jacobian'].cols(axis), active)
    if iterations:
        response = _response(cx, body_id, jac)
        diagonal = _sum12(cx, cx.binary('mul', jac, response))
        cx.issue('add', diagonal, diagonal, compliance)
        positive = cx.binary('greater', diagonal, impulse)
        safe = cx.select(positive, diagonal, 1.)
        cx.release(diagonal)
        for _ in range(iterations):
            for row, bodies in enumerate(body_id):
                current = impulse.rows(row, 1)
                error = _error(cx, (bodies,), velocity, jac.rows(row, 1), bias.rows(row, 1),
                               compliance.rows(row, 1), current)
                cx.issue('neg', error, error)
                quotient = emit_div(cx, error, safe.rows(row, 1), seed=_vector_recip, steps=0)
                cx.release(error)
                delta = cx.select(positive.rows(row, 1), quotient, 0.)
                cx.release(quotient)
                cx.issue('add', current, current, delta)
                spatial = cx.temp(1, 6)
                for axis in range(6):
                    cx.issue('copy', spatial.cols(axis), delta)
                cx.release(delta)
                for end, body in enumerate(bodies):
                    change = cx.binary('mul', response.rows(row, 1).cols(6 * end, 6), spatial)
                    dest = velocity.rows(int(body), 1)
                    cx.issue('add', dest, dest, change)
                    cx.release(change)
                cx.release(spatial)
        for tile in (response, positive, safe):
            cx.release(tile)
    residual = _error(cx, body_id, velocity, jac, bias, compliance, impulse)
    for tile in (jac, bias, compliance):
        cx.release(tile)
    return impulse, velocity, residual


def build(body_id, nbody, iterations, G=1):
    """Bind only the ordered graph, body count, sweep budget and physical group width."""
    ends = np.asarray(body_id)
    if ends.ndim != 2 or ends.shape[1] != 2 or not np.issubdtype(ends.dtype, np.integer):
        raise ValueError('expected two integer body indices per row')
    if any(not (0 <= first < nbody and 0 <= second < nbody) or first == second for first, second in ends):
        raise ValueError('expected distinct in-range bodies per row')
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    cx = _conv.Context(G)
    interface = BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions
    rows = len(ends)
    if not rows:
        @nki.jit
        def identity(velocity):
            tile = nl.ndarray(velocity.shape, nl.float32, buffer=nl.sbuf)
            out = nl.ndarray(velocity.shape, nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=velocity)
            nisa.dma_copy(dst=out, src=tile)
            return out

        cx.temp(nbody, 6)
        cx.instructions['DMA'] = 2
        return _conv.Kernel(*interface, cx.peak, identity, tuple(cx.shapes),
                            input_names=('velocity',), output_names=('velocity',))

    sizes = ((nbody, 1), (nbody, 9), (nbody, 6), (rows, 12), (rows, 1), (rows, 1), (rows, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name == 'active' else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, ends, iterations))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(inv_mass, inv_inertia, velocity, jacobian, bias, compliance, active):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((inv_mass, inv_inertia, velocity, jacobian, bias, compliance, active)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    return _conv.Kernel(*interface, cx.slot_bytes, kernel, shapes[:len(sizes)], (np.float32,) * 6 + (np.int32,))
