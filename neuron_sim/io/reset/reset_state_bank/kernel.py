"""Physical batch ports for weighted reset from a shared bank of state records."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('reset_state_bank',
                  ('state', 'bank', 'history', 'counters', 'candidates', 'weights', 'valid', 'unit', 'requested'),
                  ('state', 'history', 'counters', 'selection'))

CONDITIONAL_BINDING = Binding('reset_state_bank',
                              ('state', 'bank', 'valid', 'bank_valid', 'env_tags', 'bank_tags',
                               'weights', 'available', 'unit', 'requested'),
                              ('state', 'valid', 'record_id', 'selection'))


def _write(cx, target, source, mask):
    cx.ops.append(('write_record', target.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def _draw(cx, candidates, mass, unit, requested):
    count = mass.shape[1]
    prefix = cx.temp(1, count)
    cx.issue('copy', prefix.cols(0), mass.cols(0))
    for index in range(1, count):
        cx.issue('add', prefix.cols(index), prefix.cols(index - 1), mass.cols(index))
    total = prefix.cols(count - 1)
    target = cx.binary('mul', unit, total)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0)
    positive = cx.binary('greater', total, zero)
    selection = cx.temp(1, 3, nl.int32)
    committed = selection.cols(2)
    cx.issue('fill', selection, selection, -1)
    cx.issue('mul', committed, positive, requested)
    choice = cx.temp(1, 2, nl.int32)
    number = cx.temp(1, 1, nl.int32)
    cx.issue('fill', choice, choice, -1)
    for scan, values, threshold in ((range(count), mass, zero), (reversed(range(count)), prefix, target)):
        for index in scan:
            take = cx.binary('greater', values.cols(index), threshold)
            cx.issue('fill', number, number, index)
            cx.issue('copy_if', choice.cols(0), candidates.cols(index), take)
            cx.issue('copy_if', choice.cols(1), number, take)
            cx.release(take)
    _write(cx, selection.cols(0, 2), choice, committed)
    for tile in (prefix, target, zero, positive, choice, number):
        cx.release(tile)
    return selection


def emit(cx, state, bank, history, counters, candidates, weights, valid, unit, requested):
    """Borrow packed inputs; return state, history, counters and (source, slot, committed)."""
    mass = cx.select(valid, weights, 0)
    selection = _draw(cx, candidates, mass, unit, requested)
    cx.release(mass)
    source, committed = selection.cols(0), selection.cols(2)

    result = cx.temp(*state.shape)
    cx.issue('copy', result, state)
    match = cx.temp(1, 1, nl.uint32)
    for row in range(bank.shape[0]):
        cx.ops.append(('match_source', match.ref(), source.ref(), row))
        cx.instructions['Vector'] += 1
        _write(cx, result, bank.rows(row, 1), match)
    cx.release(match)
    cleared = []
    for original, dtype in ((history, nl.float32), (counters, nl.int32)):
        dest = cx.temp(*original.shape, dtype)
        zeros = cx.temp(*original.shape, dtype)
        cx.issue('copy', dest, original)
        cx.issue('fill', zeros, zeros, 0)
        _write(cx, dest, zeros, committed)
        cx.release(zeros)
        cleared.append(dest)
    return result, *cleared, selection


def execute_ops(tiles, ops):
    for op, dest, left, right in ops:
        if op == 'match_tags':
            tags = _conv._view(tiles, left)
            nisa.tensor_tensor(dst=_conv._view(tiles, dest), data1=tags,
                               data2=_conv._view(tiles, right).broadcast(2, tags.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif op == 'match_source':
            nisa.tensor_scalar(dst=_conv._view(tiles, dest), data=_conv._view(tiles, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'write_record':
            target = _conv._view(tiles, dest)
            mask = _conv._view(tiles, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=target, src=_conv._view(tiles, left),
                                        predicate=mask.broadcast(3, target.shape[3]))
        else:
            _conv.execute_ops(tiles, ((op, dest, left, right),))


def build(state_width, history_width, bank_size, slots, G=1):
    """Pack qpos/qvel/act and ring/reward in order; counters are cursor/length/episode_length.

    Replicate bank rows over lanes. Empty banks use one dummy row and empty
    candidate lists one invalid slot. Supply valid and requested as int32 bits.
    """
    if min(state_width, history_width) < 1 or min(bank_size, slots) < 0:
        raise ValueError('expected positive record widths and nonnegative capacities')
    cx = _conv.Context(G)
    count = max(1, slots)
    sizes = ((1, state_width), (max(1, bank_size), state_width), (1, history_width), (1, 3, nl.int32),
             (1, count, nl.int32), (1, count), (1, count, nl.int32), (1, 1), (1, 1, nl.int32))
    inputs = tuple(cx.temp(*size) for size in sizes)
    outputs = tuple(tile.slot for tile in emit(cx, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(state, bank, history, counters, candidates, weights, valid, unit, requested):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, data in enumerate((state, bank, history, counters, candidates, weights, valid, unit, requested)):
            nisa.dma_copy(dst=tiles[idx], src=data)
        execute_ops(tiles, ops)
        results = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[idx])
            results.append(out)
        return tuple(results)

    cx.instructions['DMA'] = len(inputs) + len(outputs)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def emit_conditional(cx, record_ids, state, bank, valid, bank_valid, env_tags, bank_tags,
                     weights, available, unit, requested):
    """Scan static IDs in canonical order, keeping all payloads in original bank order."""
    count = bank.shape[0]
    equal = cx.temp(count, 4)
    cx.ops.append(('match_tags', equal.ref(), bank_tags.ref(), env_tags.ref()))
    cx.instructions['Vector'] += 1
    compatible = cx.temp(count, 1)
    cx.issue('min_cols', compatible, equal)
    cx.release(equal)
    cx.issue('mul', compatible, compatible, available)
    filtered = cx.select(compatible, weights, 0)
    cx.release(compatible)
    mass = cx.temp(1, count)
    candidates = cx.temp(1, count, nl.int32)
    if not record_ids:
        cx.issue('fill', mass, mass, 0)
        cx.issue('fill', candidates, candidates, -1)
    for slot, row in enumerate(sorted(range(len(record_ids)), key=record_ids.__getitem__)):
        cx.issue('copy', mass.cols(slot), filtered.rows(row, 1))
        cx.issue('fill', candidates.cols(slot), candidates.cols(slot), row)
    cx.release(filtered)
    selection = _draw(cx, candidates, mass, unit, requested)
    cx.release(mass)
    cx.release(candidates)

    result = cx.temp(*state.shape)
    flags = cx.temp(*valid.shape, nl.int32)
    identity = cx.temp(1, 4, nl.int32)
    cx.issue('copy', result, state)
    cx.issue('copy', flags, valid)
    cx.issue('fill', identity, identity, -1)
    match = cx.temp(1, 1, nl.uint32)
    digits = cx.temp(1, 4, nl.int32)
    for row, record_id in enumerate(record_ids):
        cx.ops.append(('match_source', match.ref(), selection.cols(0).ref(), row))
        cx.instructions['Vector'] += 1
        for index in range(4):
            part = digits.cols(index)
            cx.issue('fill', part, part, (record_id >> (16 * index)) & 65535)
        _write(cx, identity, digits, match)
        _write(cx, result, bank.rows(row, 1), match)
        _write(cx, flags, bank_valid.rows(row, 1), match)
    cx.release(match)
    cx.release(digits)
    return result, flags, identity, selection


def build_conditional(state_width, valid_width, record_ids, G=1):
    """Build for a fixed bank index; changing the IDs or their order requires rebuilding.

    Concatenate qpos/qvel/act, flatten validity bits, and replicate bank rows per lane.
    Tags and returned IDs use four low-to-high 16-bit limbs in int32 columns; a
    missing ID has four -1 columns. Selection is (source, sorted slot, committed).
    Empty banks use a dummy row. Clear requested on padding lanes.
    """
    ids = tuple(record_ids)
    if min(state_width, valid_width) < 1 or any(
            not isinstance(value, (int, np.integer)) or not 0 <= int(value) < 2**63 for value in ids):
        raise ValueError('expected positive widths and nonnegative int64 IDs')
    ids = tuple(map(int, ids))
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate record ID')
    count = max(1, len(ids))
    cx = _conv.Context(G)
    sizes = ((1, state_width), (count, state_width), (1, valid_width, nl.int32), (count, valid_width, nl.int32),
             (1, 4, nl.int32), (count, 4, nl.int32), (count, 1), (count, 1, nl.int32), (1, 1), (1, 1, nl.int32))
    inputs = tuple(cx.temp(*size) for size in sizes)
    outputs = tuple(tile.slot for tile in emit_conditional(cx, ids, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(state, bank, valid, bank_valid, env_tags, bank_tags, weights, available, unit, requested):
        tiles = [nl.ndarray(shape, dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        args = (state, bank, valid, bank_valid, env_tags, bank_tags, weights, available, unit, requested)
        for idx, data in enumerate(args):
            nisa.dma_copy(dst=tiles[idx], src=data)
        execute_ops(tiles, ops)
        results = []
        for idx in outputs:
            out = nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[idx])
            results.append(out)
        return tuple(results)

    cx.instructions['DMA'] = len(inputs) + len(outputs)
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    binding = CONDITIONAL_BINDING
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)
