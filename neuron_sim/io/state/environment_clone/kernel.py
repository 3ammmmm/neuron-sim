"""Destination-owned cloning from immutable HBM rows."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.io.state.state_branch.kernel import _ids
from neuron_sim.types import Binding, Data


class CloneResult(NamedTuple):
    data: Data
    env_ids: np.ndarray
    generation: np.ndarray
    counts: np.ndarray
    written: np.ndarray


BINDING = Binding('environment_clone', ('snapshot', 'template', 'rows', 'requests'), ('state', 'status'))


def emit(cx, rows, requests):
    """Resolve a unique source per destination and increment two base-65536 digits."""
    matches = cx.temp(1, requests.shape[1])
    cx.ops.append(('match', matches.ref(), requests.rows(1, 1).ref(), rows.rows(0, 1).ref()))
    cx.instructions['Vector'] += 1
    hits, source = cx.temp(1, 1), cx.temp(1, 1)
    cx.issue('sum_cols', hits, matches)
    cx.issue('sum_cols', source, cx.binary('mul', matches, requests.rows(0, 1)))
    status = cx.temp(5, 1)
    conflict, written = status.rows(0, 1), status.rows(1, 1)
    cx.issue('ge', conflict, hits, 2.)
    cx.issue('mul', written, hits, cx.binary('lt', hits, 2.))
    carry = written
    for digit in range(2):
        dest = status.rows(2 + digit, 1)
        cx.issue('add', dest, rows.rows(1 + digit, 1), carry)
        carry = cx.binary('ge', dest, 65536.)
        cx.issue('sub', dest, dest, cx.binary('scale', carry, 65536.))
    cx.issue('copy', status.rows(4, 1), carry)
    commit = cx.binary('sub', written, carry)
    address = cx.temp(1, 1, nl.uint32)
    cx.issue('copy', address, cx.select(commit, source, rows.rows(0, 1)))
    return address, commit, status


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op == 'match':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=_conv._view(slots, right), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m=None, G=1, *, batches=1, capacity=1, width=3, inherited=0, reset=2, shared=False):
    """Pack inherited words first, then reset words (including counts), then retained words."""
    if G != 1 or min(batches, capacity, reset) < 1 or inherited < 0 or inherited + reset > width:
        raise ValueError('invalid clone layout')
    if m is not None:
        key = (__name__, G, batches, capacity, width, inherited, reset, shared)
        return m.cache(key, lambda: build(batches=batches, capacity=capacity, width=width,
                                          inherited=inherited, reset=reset, shared=shared))
    cx = _conv.Context(G)
    rows, requests = cx.temp(3, 1), cx.temp(2, capacity)
    address, commit, status = (tile.slot for tile in emit(cx, rows, requests))
    state = cx.temp(1, width, nl.int32).slot
    initial = cx.temp(1, reset, nl.int32).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    size = batches * 128
    ports = ((size, width), (1 if shared else size, reset), (size, 3, 1), (2, capacity))
    cx.instructions['DMA'] = 1 + batches * (5 + int(inherited > 0))
    cx.instructions['Vector'] = batches * (cx.instructions['Vector'] + 1)

    @nki.jit
    def clone(snapshot, template, metadata, mapping):
        slots = [nl.ndarray(shape, dtype=dtypes[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        output = nl.ndarray(snapshot.shape, dtype=nl.int32, buffer=nl.shared_hbm)
        flags = nl.ndarray((size, 5, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=slots[1], src=mapping.ap([[0, 128], [0, 1], [capacity, 2], [1, capacity]]))
        for batch in range(batches):
            start = 128 * batch
            nisa.dma_copy(dst=slots[0].reshape((128, 3, 1)), src=metadata[start:start + 128, :, :])
            _execute(slots, ops)
            record = slots[state].reshape((128, width))
            nisa.dma_copy(dst=record[:, inherited:], src=snapshot[start:start + 128, inherited:])
            if inherited:
                indices = slots[address].reshape((128, 1))
                pattern = [[width, 128], [1, inherited]]
                nisa.dma_copy(dst=record[:, :inherited],
                              src=snapshot.ap(pattern, vector_offset=indices, indirect_dim=0))
            values = slots[initial].reshape((128, reset))
            if shared:
                nisa.dma_copy(dst=values, src=template.ap([[0, 128], [1, reset]]))
            else:
                nisa.dma_copy(dst=values, src=template[start:start + 128, :])
            mask = slots[commit].reshape((128, 1)).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=record[:, inherited:inherited + reset], src=values,
                                        predicate=mask.broadcast(1, reset))
            nisa.dma_copy(dst=output[start:start + 128, :], src=record)
            nisa.dma_copy(dst=flags[start:start + 128, :, :], src=slots[status].reshape((128, 5, 1)))
        return output, flags

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        clone, ports, (np.int32, np.int32, np.float32, np.float32))


def _arrays(data):
    if not isinstance(data, Data):
        raise TypeError('expected Data')
    return {name: value for name, value in vars(data).items() if name not in ('nenv', 'dtype')}


def _unsigned(values, size, dtype):
    array = np.asarray(values)
    if (array.shape != (size,) or array.dtype.kind not in 'iu' or
            (size and (array.min() < 0 or array.max() > np.iinfo(dtype).max))):
        raise ValueError('invalid stream metadata')
    return np.ascontiguousarray(array, dtype=dtype)


def _pack(arrays, size):
    parts = []
    for array in arrays:
        words = np.ascontiguousarray(array).view(np.int32) if array.itemsize >= 4 else array.astype(np.int32)
        parts.append(words.reshape(len(array), -1))
    packed = np.concatenate(parts, axis=1)
    result = np.empty((size, packed.shape[1]), np.int32)
    result[:len(packed)] = packed
    result[len(packed):] = packed[0]
    return result


def environment_clone(data, src_ids, dst_ids, *, env_ids, generation, counts, inherit=(), template=None,
                      reset=(), launch=None):
    """Publish private outputs only after every destination has passed device validation."""
    old = _arrays(data)
    size = data.nenv
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    src, dst = _ids(src_ids, size), _ids(dst_ids, size)
    if src.size != dst.size or isinstance(inherit, str) or isinstance(reset, str):
        raise ValueError('invalid mapping or field collections')
    inherit, reset = tuple(inherit), tuple(reset)
    names = inherit + reset
    if any(not isinstance(name, str) or name not in old for name in names) or len(set(names)) != len(names):
        raise ValueError('expected distinct known fields')
    if reset and template is None:
        raise ValueError('reset requires a template')
    initial = {}
    if template is not None:
        initial = _arrays(template)
        if (template.nenv not in (1, size) or template.dtype != data.dtype or initial.keys() != old.keys() or
                any(initial[key].dtype != value.dtype or initial[key].shape[1:] != value.shape[1:]
                    for key, value in old.items())):
            raise ValueError('incompatible template')
    identities = _unsigned(env_ids, size, np.uint32)
    episodes = _unsigned(generation, size, np.uint32)
    positions = _unsigned(counts, size, np.uint64)
    if np.unique(identities).size != size:
        raise ValueError('duplicate stream IDs')
    if not size:
        return CloneResult(data.replace(**{key: value.copy() for key, value in old.items()}), identities.copy(),
                           episodes.copy(), positions.copy(), np.zeros(0, bool))
    if size > 2**24:
        raise ValueError('row numbers must be exact float32 integers')
    batches = (size + 127) // 128
    padded = batches * 128
    shared = not reset or template.nenv == 1
    order = (*names, *(key for key in old if key not in names))
    widths = {key: prod(value.shape[1:]) * max(1, value.itemsize // 4) for key, value in old.items()}
    inherited = sum(widths[key] for key in inherit)
    fields = [old[key] for key in order]
    fields.insert(len(names), positions)
    snapshot = _pack([*fields, identities], padded)
    defaults = _pack([*(initial[key] for key in reset), np.zeros(1 if shared else size, np.uint64)],
                     1 if shared else padded)
    rows = np.zeros((padded, 3, 1), np.float32)
    rows[:size, 0, 0] = np.arange(size)
    rows[:size, 1:, 0] = episodes.view(np.uint16).reshape(size, 2)
    mapping = np.stack((src.ravel(), dst.ravel())).astype(np.float32) if src.size else np.array([[0], [-1]], np.float32)
    program = build(batches=batches, capacity=mapping.shape[1], width=snapshot.shape[1],
                    inherited=inherited, reset=defaults.shape[1], shared=shared)
    args = (snapshot, defaults, rows, mapping)
    output, status = program.simulate_batch(*args) if launch is None else launch(program, *args)
    status = status[:size, :, 0]
    if status[:, 0].any():
        raise ValueError('duplicate destinations')
    if status[:, 4].any():
        raise OverflowError('generation would reuse a stream address')
    result = {}
    offset = 0
    for index, key in enumerate(order):
        if index == len(names):
            offset += 2
        array = old[key]
        words = output[:size, offset:offset + widths[key]].copy()
        values = words.view(array.dtype) if array.itemsize >= 4 else words.astype(array.dtype)
        result[key] = values.reshape(array.shape)
        offset += widths[key]
    end = inherited + defaults.shape[1]
    counts_out = output[:size, end - 2:end].copy().view(np.uint64).ravel()
    generation_out = status[:, 2:4].astype(np.uint16, order='C').view(np.uint32).ravel()
    return CloneResult(data.replace(**result), output[:size, -1].copy().view(np.uint32), generation_out,
                       counts_out, status[:, 1].astype(bool))
