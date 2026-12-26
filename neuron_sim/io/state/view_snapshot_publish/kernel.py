"""Coherent snapshot publication with explicit, per-environment history ports."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

_STATE = ('header', 'frames', 'pending', 'buffers', 'valid')
BINDING = Binding('view_snapshot_publish', ('values', 'tags', 'reset', *_STATE), (*_STATE, 'published'))
_Data = make_data_class((*BINDING.reads, 'published'))


def _words(tags):
    """Base 65536, least significant first, with a signed leading digit."""
    digits = np.ascontiguousarray(tags, dtype='<i8').view('<u2').reshape(-1, 4).astype(np.int32)
    digits[:, 3] = digits[:, 3].astype(np.int16)
    return digits


def _unpack(digits):
    return digits.astype('<u2').view('<i8').reshape(digits.shape[:-1])


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, operand = instruction
        if kind in ('expand', 'masked', 'equal'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            if kind == 'equal':
                nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, operand), op=nl.equal,
                                   engine=nisa.vector_engine)
            else:
                tile = src if kind == 'expand' else _conv._view(slots, operand).view(nl.uint32)
                for axis in (2, 3):
                    if tile.shape[axis] != dst.shape[axis]:
                        tile = tile.broadcast(axis, dst.shape[axis])
                if kind == 'expand':
                    nisa.tensor_copy(dst=dst, src=tile, engine=nisa.vector_engine)
                else:
                    nisa.tensor_copy_predicated(dst=dst, src=src, predicate=tile)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, widths, required):
    """Reduce tag lanes together, then transfer heterogeneous payload slices by predicate."""
    fields = cx.fields
    count = len(widths)

    def vector(op, dst, src, other=None):
        cx.ops.append((op, dst.ref(), src.ref(), None if other is None else other.ref()))
        cx.instructions['Vector'] += 1

    def repeat(tag):
        result = cx.temp(count, 4, nl.int32)
        vector('expand', result, tag)
        return result

    def equal(left, right):
        bits = cx.temp(count, 4)
        vector('equal', bits, left, right)
        result = cx.temp(count, 1)
        cx.issue('min_cols', result, bits)
        cx.release(bits)
        return result

    def newer(left, right):
        higher = cx.binary('greater', left, right)
        differs = cx.binary('greater', right, left)
        cx.issue('add', differs, differs, higher)
        result = cx.binary('copy', higher.cols(0))
        for digit in range(1, 4):
            cx.issue('copy_if', result, higher.cols(digit), differs.cols(digit))
        cx.release(higher)
        cx.release(differs)
        return result

    keep = cx.binary('lt', fields['reset'], 1)

    def restored(source, empty_frame=False):
        target = cx.temp(*source.shape, cx.dtypes[source.slot])
        if empty_frame:
            cx.issue('fill', target.cols(0, 3), target.cols(0, 3), 65535.)
            cx.issue('fill', target.cols(3), target.cols(3), -1.)
        else:
            cx.issue('fill', target, target, 0.)
        vector('masked', target, source, keep)
        return target

    header = cx.temp(1, 9, nl.int32)
    generation, visible, front = header.cols(0, 4), header.cols(4, 4), header.cols(8)
    carry = fields['reset']
    for digit in range(4):
        total = cx.binary('add', fields['header'].cols(digit), carry)
        if digit < 3:
            carry = cx.binary('ge', total, 65536)
            offset = cx.binary('scale', carry, 65536.)
            cx.issue('sub', generation.cols(digit), total, offset)
            cx.release(offset)
        else:
            cx.issue('copy', generation.cols(digit), total)
        cx.release(total)
    cx.issue('fill', visible.cols(0, 3), visible.cols(0, 3), 65535.)
    cx.issue('fill', visible.cols(3), visible.cols(3), -1.)
    vector('masked', visible, fields['header'].cols(4, 4), keep)
    cx.issue('mul', front, fields['header'].cols(8), keep)

    frames = restored(fields['frames'], True)
    incoming = fields['tags'].cols(0, 4)
    accept = equal(fields['tags'].cols(4, 4), repeat(generation))
    cx.issue('mul', accept, accept, fields['tags'].cols(8))
    for previous in (frames, repeat(visible)):
        advance = newer(incoming, previous)
        cx.issue('mul', accept, accept, advance)
        cx.release(advance)
    vector('masked', frames, incoming, accept)

    next_frame = frames.rows(required[0], 1)
    matches = equal(frames, repeat(next_frame))
    publish = newer(next_frame, visible)
    for index in required[1:]:
        cx.issue('mul', publish, publish, matches.rows(index, 1))

    pending = restored(fields['pending'])
    record = cx.temp(*pending.shape)
    cx.issue('fill', record, record, 0.)
    start = 0
    for index, width in enumerate(widths):
        part = pending.cols(start, width)
        vector('masked', part, fields['values'].cols(start, width), accept.rows(index, 1))
        vector('masked', record.cols(start, width), part, matches.rows(index, 1))
        start += width

    buffers = restored(fields['buffers'])
    valid = restored(fields['valid'])
    bits = cx.temp(count, 1, nl.int32)
    cx.issue('copy', bits, matches)
    back = cx.binary('lt', front, 1)
    for slot, selected in enumerate((front, back)):
        write = cx.binary('mul', publish, selected)
        vector('masked', buffers.rows(slot, 1), record, write)
        vector('masked', valid.cols(slot), bits, write)
    vector('masked', visible, next_frame, publish)
    next_front = cx.temp(1, 1, nl.int32)
    cx.issue('copy', next_front, back)
    cx.issue('copy_if', front, next_front, publish)
    published = cx.temp(1, 1, nl.int32)
    cx.issue('copy', published, publish)
    return header, frames, pending, buffers, valid, published


def build(m, G=1):
    """Static layout: (field widths in template order, required field indices)."""
    widths, required = m
    if not required or any(index < 0 or index >= len(widths) for index in required) or min(widths) < 0:
        raise ValueError('invalid snapshot layout')
    widths = tuple(max(1, width) for width in widths)
    count, width = len(widths), sum(widths)
    cx = _conv.Context(G)
    sizes = ((1, width), (count, 9), (1, 1), (1, 9), (count, 4), (1, width), (2, width), (count, 2))
    types = tuple(np.float32 if name in ('values', 'pending', 'buffers') else np.int32 for name in BINDING.reads)
    for name, size, dtype in zip(BINDING.reads, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.float32 if dtype == np.float32 else nl.int32)
    outputs = tuple(tile.slot for tile in emit(cx, widths, required))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def snapshot(values, tags, reset, header, frames, pending, buffers, valid):
        inputs = (values, tags, reset, header, frames, pending, buffers, valid)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        out = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=out[index], src=slots[outputs[index]])
        return out[0], out[1], out[2], out[3], out[4], out[5]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        snapshot, shapes[:len(sizes)], types)


class ViewSnapshotPublisher:
    """Float32 publisher; only layout, input validation and transport run on the host."""

    def __init__(self, templates, required):
        self.required = tuple(required)
        if not self.required or not set(self.required) <= templates.keys():
            raise ValueError('required must be a nonempty subset of template fields')
        first = templates[self.required[0]]
        if first.ndim != 2:
            raise ValueError('expected field matrices')
        nenv = len(first)
        self._layout = {}
        width = 0
        for index, (name, field) in enumerate(templates.items()):
            if field.ndim != 2 or len(field) != nenv or field.dtype != np.float32:
                raise ValueError('expected matching float32 matrices')
            self._layout[name] = index, slice(width, width + field.shape[1])
            width += max(1, field.shape[1])
        widths = tuple(field.shape[1] for field in templates.values())
        self.kernel = build((widths, tuple(self._layout[name][0] for name in self.required)))
        count = len(widths)
        header = np.zeros((nenv, 9), np.int32)
        header[:, 4:8] = _words(np.full(nenv, -1))
        frames = np.zeros((nenv, count, 4), np.int32)
        frames[:] = header[:, None, 4:8]
        values = np.zeros((nenv, width), np.float32)
        self._data = _Data(nenv, np.float32, values, np.zeros((nenv, count, 9), np.int32), np.zeros(nenv, bool),
                           header, frames, values.copy(), np.zeros((nenv, 2, width), np.float32),
                           np.zeros((nenv, count, 2), bool), np.zeros(nenv, bool))
        self._expose()

    def _expose(self):
        data = self._data
        self.generation = _unpack(data.header[:, :4])
        self.frame = _unpack(data.header[:, 4:8])
        self.front = data.header[:, 8].astype(np.int64)
        self.buffers = {name: data.buffers[:, :, part] for name, (_, part) in self._layout.items()}
        self.valid = {name: data.valid[:, index] for name, (index, _) in self._layout.items()}

    def publish(self, candidates, *, reset_ids=()):
        data = self._data
        tags, values = np.zeros_like(data.tags), np.zeros_like(data.values)
        for name, (value, frame, generation, complete) in candidates.items():
            index, part = self._layout[name]
            if value.shape != values[:, part].shape or value.dtype != np.float32:
                raise ValueError(f'{name}: candidate does not match template')
            for tag in (frame, generation):
                if tag.shape != self.frame.shape or tag.dtype.kind != 'i':
                    raise ValueError('frame and generation must be signed integer vectors')
            if complete.shape != self.frame.shape or complete.dtype != bool:
                raise ValueError('complete must be a boolean vector')
            values[:, part] = value
            tags[:, index, :4] = _words(frame)
            tags[:, index, 4:8] = _words(generation)
            tags[:, index, 8] = complete
        ids = np.asarray(reset_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
            raise ValueError('reset_ids must be an integer vector')
        if (ids < 0).any() or (ids >= data.nenv).any():
            raise IndexError('reset_ids outside batch')
        reset = np.zeros(data.nenv, bool)
        reset[ids.astype(np.int64)] = True
        if (self.generation[reset] == np.iinfo(np.int64).max).any():
            raise OverflowError('generation exhausted')
        self._data = self.kernel.simulate(data.replace(values=values, tags=tags, reset=reset))
        self._expose()
        return self._data.published.copy()

    def read(self):
        selection = np.arange(self._data.nenv), self.front
        return ({name: data[selection] for name, data in self.buffers.items()},
                {name: bits[selection] for name, bits in self.valid.items()})
