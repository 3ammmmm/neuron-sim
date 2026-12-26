"""Independent signed tetrahedron projections on resident particle tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_volume', ('xpos', 'invmass', 'rest_volume', 'strength', 'valid'),
                  ('move_first', 'move_second', 'move_third', 'move_fourth', 'volume', 'solvable'))


def _geometry(cx, endpoints):
    fields = cx.fields
    origin, second, third, fourth = [conv.gather_static(cx, fields['xpos'], nodes) for nodes in endpoints.T]
    for edge in (second, third, fourth):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normals = (emit_cross(cx, third, fourth), emit_cross(cx, fourth, second), emit_cross(cx, second, third))
    triple = emit_dot3(cx, second, normals[0])
    cx.issue('scale', fields['volume'], triple, 1 / 6)
    cx.release(triple)
    for edge in (second, third, fourth):
        cx.release(edge)
    for normal in normals:
        cx.issue('scale', normal, normal, 1 / 6)
    first = cx.binary('add', normals[0], normals[1])
    cx.issue('add', first, first, normals[2])
    cx.issue('neg', first, first)
    return first, *normals


def emit(cx, model, constants):
    fields = cx.fields
    gradients = _geometry(cx, model)
    weights = [conv.gather_static(cx, fields['invmass'], nodes) for nodes in model.T]
    denominator = cx.temp(len(model), 1)
    cx.issue('fill', denominator, denominator, 0.)
    for gradient, weight in zip(gradients, weights, strict=True):
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', denominator, denominator, term)
        cx.release(term)
    zero = cx.binary('fill', denominator, 0.)
    positive = cx.binary('greater', denominator, zero)
    cx.release(zero)
    active = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    cx.issue('copy', fields['solvable'], active)
    safe = cx.select(active, denominator, 1.)
    cx.release(denominator)
    residual = cx.binary('sub', fields['rest_volume'], fields['volume'])
    cx.issue('mul', residual, residual, fields['strength'])
    numerator = cx.select(active, residual, 0.)
    cx.release(residual)
    cx.release(active)
    scale = emit_div(cx, numerator, safe)
    cx.release(numerator)
    cx.release(safe)
    for name, gradient, weight in zip(BINDING.writes[:4], gradients, weights, strict=True):
        cx.issue('mul', weight, weight, scale)
        for axis in range(3):
            cx.issue('mul', fields[name].cols(axis), gradient.cols(axis), weight)
        cx.release(weight)
        cx.release(gradient)
    cx.release(scale)


def build(endpoints, nparticle, G=1):
    nodes = np.asarray(endpoints)
    if nodes.ndim != 2 or nodes.shape[1] != 4 or not np.issubdtype(nodes.dtype, np.integer):
        raise ValueError('expected integer endpoint quadruples')
    if np.any(nodes < 0) or np.any(nodes >= nparticle):
        raise ValueError('endpoint outside particle range')
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = nparticle if name in ('xpos', 'invmass') else len(nodes)
        width = 3 if name in ('xpos', *BINDING.writes[:4]) else 1
        dtype = nl.int32 if name in ('valid', 'solvable') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, nodes, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def volume_kernel(xpos, invmass, rest_volume, strength, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((xpos, invmass, rest_volume, strength, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       volume_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 4 + (np.int32,))
