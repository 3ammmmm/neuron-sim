"""Independent observation rings with runtime ages and predicated frame copies."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('observation_history', ('obs', 'ring', 'cursor', 'length', 'ages', 'active', 'reset', 'fill'),
                  ('ring', 'cursor', 'length', 'indices', 'view', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes[3:])


class HistorySpec(NamedTuple):
    capacity: int
    width: int
    nages: int


class HistoryResult(NamedTuple):
    ring: np.ndarray
    cursor: np.ndarray
    length: np.ndarray
    indices: np.ndarray
    view: np.ndarray
    valid: np.ndarray


def bind(obs, ring, cursor, length, ages, *, active=None, reset_ids=(), fill_value=0):
    if obs.ndim != 2 or obs.dtype != np.float32:
        raise ValueError('obs must be a float32 frame')
    if ring.ndim != 3 or ring.shape[::2] != obs.shape or ring.dtype != obs.dtype or not ring.shape[1]:
        raise ValueError('ring must match obs and have positive capacity')
    nenv, capacity, width = ring.shape
    for name, values, limit in (('cursor', cursor, capacity - 1), ('length', length, capacity)):
        if values.shape != (nenv,) or values.dtype.kind not in 'iu' or (values < 0).any() or (values > limit).any():
            raise ValueError(f'invalid {name}')
    ages, ids = np.asarray(ages), np.asarray(reset_ids)
    for name, values in (('ages', ages), ('reset_ids', ids)):
        if values.ndim != 1 or (values.size and values.dtype.kind not in 'iu'):
            raise ValueError(f'invalid {name}')
    if (ages < 0).any():
        raise ValueError('negative ages')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(int)] = True
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != np.bool_:
        raise ValueError('invalid active mask')
    spec = HistorySpec(capacity, width, len(ages))
    if not width:
        obs = np.zeros((nenv, 1), np.float32)
        ring = np.zeros((nenv, capacity, 1), np.float32)
    packed = ages.clip(max=np.iinfo(np.int32).max).astype(np.int32) if ages.size else np.zeros(1, np.int32)
    shape = (nenv, len(packed))
    data = _Data(nenv, np.float32, obs, ring, cursor.astype(int), length.astype(int),
                 np.broadcast_to(packed, shape), active, reset, np.full(nenv, fill_value, np.float32),
                 np.empty(shape, int), np.empty((*shape, obs.shape[1]), np.float32), np.empty(shape, bool))
    return spec, data


def emit(cx, spec):
    fields = cx.fields
    ring, cursor, length = fields['ring'], fields['cursor'], fields['length']
    active, reset = fields['active'], fields['reset']
    indices, view, valid = fields['indices'], fields['view'], fields['valid']

    def issue(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
        cx.instructions['Vector'] += 1

    zero = cx.temp(1, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    for state in (cursor, length):
        cx.issue('copy_if', state, zero, reset)
    blank = cx.temp(1, 1)
    cx.issue('fill', blank, blank, 0.)
    issue('masked', ring, blank, reset)
    match = cx.temp(1, 1, nl.int32)
    for slot in range(spec.capacity):
        issue('equal', match, cursor, slot)
        cx.issue('mul', match, match, active)
        issue('masked', ring.rows(slot, 1), fields['obs'], match)
    cx.issue('add', cursor, cursor, active)
    issue('equal', match, cursor, spec.capacity)
    cx.issue('copy_if', cursor, zero, match)
    cx.issue('add', length, length, active)
    issue('cap', length, length, spec.capacity)
    for tile in (zero, blank, match):
        cx.release(tile)

    cx.issue('fill', indices, indices, -1)
    issue('expand', view, fields['fill'])
    if not spec.nages:
        cx.issue('fill', valid, valid, 0)
        return
    ages = fields['ages']
    offset = cx.temp(spec.nages, 1, nl.int32)
    mask = cx.temp(spec.nages, 1, nl.int32)
    issue('expand', offset, length)
    cx.issue('greater', valid, offset, ages)
    issue('expand', offset, cursor)
    cx.issue('offset', offset, offset, -1)
    cx.issue('sub', offset, offset, ages)
    cx.issue('lt', mask, offset, 0)
    cx.issue('scale', mask, mask, spec.capacity)
    cx.issue('add', offset, offset, mask)
    cx.issue('copy_if', indices, offset, valid)
    for slot in range(spec.capacity):
        issue('equal', mask, indices, slot)
        issue('masked', view, ring.rows(slot, 1), mask)
    cx.release(offset)
    cx.release(mask)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, source)
        if kind == 'equal' or kind == 'cap':
            op = nl.equal if kind == 'equal' else nl.minimum
            nisa.tensor_scalar(dst=dst, data=src, op0=op, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'expand' or kind == 'masked':
            if src.shape[2] != dst.shape[2]:
                src = src.broadcast(2, dst.shape[2])
            if src.shape[3] != dst.shape[3]:
                src = src.broadcast(3, dst.shape[3])
            if kind == 'expand':
                nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
            else:
                mask = _conv._view(slots, arg).view(nl.uint32)
                if mask.shape[2] != dst.shape[2]:
                    mask = mask.broadcast(2, dst.shape[2])
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask.broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m: HistorySpec, G=1):
    if m.capacity < 1 or m.width < 0 or m.nages < 0:
        raise ValueError('invalid history dimensions')
    cx = _conv.Context(G)
    width, count = max(1, m.width), max(1, m.nages)
    for name in BINDING.reads + BINDING.writes[3:]:
        rows = m.capacity if name == 'ring' else count if name in ('ages', 'indices', 'view', 'valid') else 1
        cols = width if name in ('obs', 'ring', 'view') else 1
        dtype = nl.float32 if name in ('obs', 'ring', 'fill', 'view') else nl.int32
        cx.fields[name] = cx.temp(rows, cols, dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(obs, ring, cursor, length, ages, active, reset, fill):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate((obs, ring, cursor, length, ages, active, reset, fill)):
            nisa.dma_copy(dst=slots[index], src=value)
        _execute(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    inputs = tuple(np.float32 if dtype == nl.float32 else np.int32 for dtype in dtypes[:8])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], inputs)


def unpack(spec, data):
    return HistoryResult(data.ring[..., :spec.width], data.cursor, data.length, data.indices[:, :spec.nages],
                         data.view[:, :spec.nages, :spec.width], data.valid[:, :spec.nages])


def observation_history(obs, ring, cursor, length, ages, *, active=None, reset_ids=(), fill_value=0):
    spec, data = bind(obs, ring, cursor, length, ages, active=active, reset_ids=reset_ids, fill_value=fill_value)
    return unpack(spec, build(spec).simulate(data))
