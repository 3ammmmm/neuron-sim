"""Fixed-round torque sharing on independent shafts with runtime branch availability."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('drive_branch_fallback',
                  ('request', 'available', 'positive_capacity', 'negative_capacity', 'weight',
                   'recovery', 'recovery_step'),
                  ('branch_torque', 'unmet', 'shaft_torque', 'recovery'))
Frame = make_data_class((*BINDING.reads, *BINDING.writes[:3]))


class BranchResult(NamedTuple):
    branch_torque: np.ndarray
    unmet: np.ndarray
    shaft_torque: np.ndarray
    recovery: np.ndarray


def _expand(cx, column, width):
    result = cx.temp(column.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), column)
    return result


def _sum(cx, branches):
    total = cx.temp(branches.shape[0], 1)
    cx.issue('sum_cols', total, branches)
    return total


def emit(cx, nbranch):
    """Borrow the input fields and bind new resident outputs, including next recovery."""
    fields, op = cx.fields, cx.binary
    request = fields['request']
    if not nbranch:
        fields['shaft_torque'] = op('fill', request, 0.)
        fields['unmet'] = op('copy', request)
        return

    ramp = op('add', fields['recovery'], fields['recovery_step'])
    one = op('fill', ramp, 1.)
    above = op('greater', ramp, one)
    cx.issue('copy_if', ramp, one, above)
    recovery = cx.select(fields['available'], ramp, 0.)
    fields['recovery'] = recovery
    _release(cx, ramp, one, above)

    reverse = op('lt', request, 0.)
    negative = _expand(cx, reverse, nbranch)
    cx.release(reverse)
    capacity = cx.select(negative, fields['negative_capacity'], fields['positive_capacity'])
    cx.issue('mul', capacity, capacity, recovery)
    free = op('mul', fields['weight'], recovery)
    zero = op('fill', free, 0.)
    excluded = op('le', capacity, 0.)
    cx.issue('copy_if', free, zero, excluded)
    cx.release(excluded)
    locked = op('fill', free, 0.)
    demand = op('abs', request)
    for turn in range(nbranch):
        used = _sum(cx, locked)
        rest = op('sub', demand, used)
        positive = op('greater', demand, used)
        remaining = cx.select(positive, rest, 0.)
        _release(cx, used, rest, positive)
        total = _sum(cx, free)
        empty = op('le', total, 0.)
        unit = op('fill', total, 1.)
        cx.issue('copy_if', total, unit, empty)
        _release(cx, empty, unit)
        inverse = emit_recip(cx, total)
        factor = _expand(cx, inverse, nbranch)
        share = op('mul', free, factor)
        amount = _expand(cx, remaining, nbranch)
        cx.issue('mul', share, share, amount)
        _release(cx, total, inverse, factor, remaining, amount)
        saturated = op('greater', share, capacity)
        if turn + 1 < nbranch:
            cx.issue('copy_if', locked, capacity, saturated)
            cx.issue('copy_if', free, zero, saturated)
        else:
            cx.issue('copy_if', share, capacity, saturated)
            cx.issue('add', locked, locked, share)
        _release(cx, saturated, share)
    _release(cx, free, demand, capacity)
    signed = op('neg', locked)
    cx.issue('copy_if', locked, signed, negative)
    inactive = op('ge', signed, 0.)
    cx.issue('copy_if', locked, zero, inactive)
    _release(cx, signed, negative, zero, inactive)
    fields['branch_torque'] = locked
    fields['shaft_torque'] = _sum(cx, locked)
    fields['unmet'] = op('sub', request, fields['shaft_torque'])


def build(naxis, nbranch, G=1):
    """Specialize only the shaft and branch counts and physical batch width."""
    if type(naxis) is not int or naxis < 1 or type(nbranch) is not int or nbranch < 0:
        raise ValueError('expected positive shaft count and nonnegative branch count')
    cx = _conv.Context(G)
    reads = BINDING.reads if nbranch else ('request',)
    writes = BINDING.writes if nbranch else ('unmet', 'shaft_torque')
    for name in reads:
        dtype = nl.int32 if name == 'available' else nl.float32
        cx.fields[name] = cx.temp(naxis, 1 if name == 'request' else nbranch, dtype)
    emit(cx, nbranch)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(reads) + len(writes)

    @nki.jit
    def kernel(request, available=None, positive_capacity=None, negative_capacity=None, weight=None,
               recovery=None, recovery_step=None):
        args = request, available, positive_capacity, negative_capacity, weight, recovery, recovery_step
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name == 'available' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(reads)], types, reads, writes)


def frame(request, available, positive_capacity, negative_capacity, weight, recovery=1., recovery_step=1.):
    """Pack broadcast parameters without computing any branch decisions on the host."""
    request, available = np.asarray(request), np.asarray(available)
    if request.ndim != 2 or request.dtype != np.float32 or not np.isfinite(request).all():
        raise ValueError('expected finite float32 request matrix')
    if available.ndim != 3 or available.shape[:2] != request.shape or available.dtype != np.bool_:
        raise ValueError('expected boolean availability per environment, shaft and branch')
    params = []
    for value in (positive_capacity, negative_capacity, weight, recovery, recovery_step):
        array = np.broadcast_to(np.asarray(value, np.float32), available.shape)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('expected finite nonnegative parameters')
        params.append(array)
    if any((array > 1).any() for array in params[-2:]):
        raise ValueError('expected recovery fractions in [0, 1]')
    return Frame(len(request), np.float32, request, available, *params, np.empty(available.shape, np.float32),
                 np.empty_like(request), np.empty_like(request))


def run(request, available, positive_capacity, negative_capacity, weight, recovery=1., recovery_step=1.):
    data = frame(request, available, positive_capacity, negative_capacity, weight, recovery, recovery_step)
    result = build(*data.available.shape[1:]).simulate(data)
    return BranchResult(*(getattr(result, name) for name in BINDING.writes))
