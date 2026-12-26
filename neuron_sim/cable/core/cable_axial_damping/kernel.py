"""Directed cable dampers on runtime endpoint pairs."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _rescale
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class AxialDamping(NamedTuple):
    force_start: np.ndarray
    force_end: np.ndarray
    extension_rate: np.ndarray
    edge_valid: np.ndarray


_VECTORS = ('start', 'end', 'velocity_start', 'velocity_end')
BINDING = Binding('cable_axial_damping', _VECTORS + ('damping', 'valid'), AxialDamping._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _difference(cx, start, end, mask):
    delta = cx.temp(*start.shape)
    for col in range(3):
        left = cx.select(mask, start.cols(col), 0.)
        right = cx.select(mask, end.cols(col), 0.)
        cx.issue('sub', delta.cols(col), right, left)
        cx.release(left)
        cx.release(right)
    return delta


def emit(cx):
    fields = cx.fields
    tangent = _difference(cx, fields['start'], fields['end'], fields['valid'])
    cx.release(_rescale(cx, tangent))
    squared = emit_dot3(cx, tangent, tangent)
    zero = cx.binary('fill', squared, 0.)
    valid = cx.temp(*squared.shape, nl.int32)
    cx.issue('greater', valid, squared, zero)
    cx.release(zero)
    safe = cx.select(valid, squared, 1.)
    cx.release(squared)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    for col in range(3):
        component = cx.select(valid, tangent.cols(col), 0.)
        cx.issue('mul', tangent.cols(col), component, inverse)
        cx.release(component)
    cx.release(inverse)

    relative = _difference(cx, fields['velocity_start'], fields['velocity_end'], valid)
    rate = emit_dot3(cx, relative, tangent)
    cx.release(relative)
    magnitude = cx.binary('mul', fields['damping'], rate)
    for col in range(3):
        cx.issue('mul', tangent.cols(col), tangent.cols(col), magnitude)
    cx.release(magnitude)
    fields.update(force_start=tangent, force_end=cx.binary('neg', tangent), extension_rate=rate, edge_valid=valid)


def build(nedge=1, G=1):
    """Specialize the flattened edge count, not runtime endpoint or damping values."""
    if type(nedge) is not int or nedge < 1:
        raise ValueError('expected a positive edge count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        width = 3 if name in _VECTORS else 1
        cx.fields[name] = cx.temp(nedge, width, nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(start, end, velocity_start, velocity_end, damping, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((start, end, velocity_start, velocity_end, damping, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 5 + (np.int32,))


def run(start, end, velocity_start, velocity_end, damping, valid) -> AxialDamping:
    """Simulate the float32 contract with arbitrary leading edge axes."""
    vectors = (end, velocity_start, velocity_end)
    if start.ndim < 2 or start.shape[-1] != 3 or any(vector.shape != start.shape for vector in vectors):
        raise ValueError('expected matching position and velocity shapes (nenv, ..., 3)')
    if start.dtype != np.float32 or any(vector.dtype != start.dtype for vector in vectors):
        raise ValueError('expected matching float32 positions and velocities')
    shape = start.shape[:-1]
    damping = np.broadcast_to(np.asarray(damping, dtype=start.dtype), shape)
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    if any(not 0 <= value < np.inf for value in damping.flat):
        raise ValueError('damping must be finite and nonnegative')
    data = _CableData(shape[0], start.dtype, start, end, velocity_start, velocity_end, damping, valid,
                      np.empty_like(start), np.empty_like(end), np.empty(shape, np.float32), np.empty(shape, bool))
    result = build(prod(shape[1:])).simulate(data) if start.size else data
    return AxialDamping(*(getattr(result, name) for name in BINDING.writes))
