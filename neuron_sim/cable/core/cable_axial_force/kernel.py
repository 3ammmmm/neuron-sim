"""Axial cable springs on independent runtime endpoint pairs."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.types import Binding, make_data_class


class AxialForce(NamedTuple):
    force_start: np.ndarray
    force_end: np.ndarray
    extension: np.ndarray
    edge_valid: np.ndarray


BINDING = Binding('cable_axial_force', ('start', 'end', 'rest_length', 'stiffness', 'valid'), AxialForce._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _unit_and_length(cx, delta):
    """For a single nonzero component the norm is L1 and the unit vector is its sign."""
    absolute = cx.binary('abs', delta)
    zero = cx.binary('le', absolute, 0.)
    norm = cx.temp(delta.shape[0], 1)
    cx.issue('sum_cols', norm, zero)
    axial = cx.binary('ge', norm, 2.)
    cx.issue('sum_cols', norm, absolute)
    cx.release(absolute)
    sign = cx.binary('lt', delta, 0.)
    cx.issue('scale', sign, sign, -2.)
    cx.issue('offset', sign, sign, 1.)
    cx.issue('sub', sign, sign, zero)
    cx.release(zero)
    undo = _rescale(cx, delta)
    length, defined = _normalize(cx, delta, 0.)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    cx.issue('copy_if', length, norm, axial)
    for col in range(3):
        cx.issue('copy_if', delta.cols(col), sign.cols(col), axial)
    for tile in (norm, sign, axial):
        cx.release(tile)
    return length, defined


def emit(cx):
    fields = cx.fields
    mask = fields['valid']
    force = cx.temp(*fields['start'].shape)
    for col in range(3):
        start = cx.select(mask, fields['start'].cols(col), 0.)
        end = cx.select(mask, fields['end'].cols(col), 0.)
        cx.issue('sub', force.cols(col), end, start)
        cx.release(start)
        cx.release(end)
    length, defined = _unit_and_length(cx, force)
    cx.issue('sub', length, length, fields['rest_length'])
    extension = cx.select(mask, length, 0.)
    cx.release(length)
    stiffness = cx.select(defined, fields['stiffness'], 0.)
    cx.issue('mul', stiffness, stiffness, extension)
    for col in range(3):
        cx.issue('mul', force.cols(col), force.cols(col), stiffness)
    cx.release(stiffness)
    edge_valid = cx.temp(*defined.shape, nl.int32)
    cx.issue('copy', edge_valid, defined)
    cx.release(defined)
    fields.update(force_start=force, force_end=cx.binary('neg', force), extension=extension, edge_valid=edge_valid)


def build(nedge=1, G=1):
    """Specialize only the flattened edge count and physical batch width."""
    if type(nedge) is not int or nedge < 1:
        raise ValueError('expected a positive edge count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        width = 3 if name in ('start', 'end') else 1
        cx.fields[name] = cx.temp(nedge, width, nl.int32 if name == 'valid' else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(start, end, rest_length, stiffness, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((start, end, rest_length, stiffness, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 4 + (np.int32,))


def run(start, end, rest_length, stiffness, valid):
    """Simulate float32 inputs with arbitrary leading edge axes."""
    if start.ndim < 2 or start.shape[-1] != 3 or start.shape != end.shape:
        raise ValueError('expected matching endpoint shapes (nenv, ..., 3)')
    if start.dtype != np.float32 or end.dtype != start.dtype:
        raise ValueError('expected float32 endpoints')
    shape = start.shape[:-1]
    rest_length = np.broadcast_to(np.asarray(rest_length, dtype=start.dtype), shape)
    stiffness = np.broadcast_to(np.asarray(stiffness, dtype=start.dtype), shape)
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    if any(not 0 < value < np.inf for value in rest_length.flat):
        raise ValueError('rest_length must be finite and positive')
    if any(not 0 <= value < np.inf for value in stiffness.flat):
        raise ValueError('stiffness must be finite and nonnegative')
    data = _CableData(shape[0], start.dtype, start, end, rest_length, stiffness, valid,
                      np.empty_like(start), np.empty_like(end), np.empty(shape, np.float32), np.empty(shape, bool))
    result = build(prod(shape[1:])).simulate(data) if start.size else data
    return AxialForce(*(getattr(result, name) for name in BINDING.writes))
