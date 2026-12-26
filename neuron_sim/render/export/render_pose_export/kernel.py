"""Publish MuJoCo world poses from independently versioned device fields."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.export.render_pose_export.static import BINDING, SOURCES, STAGES, scene_objects, source_groups
from neuron_sim.types import Model

__all__ = ['BINDING', 'STAGES', 'build', 'emit']
_TAGS = ('source_frame', 'source_generation', 'pending_frame', 'generation', 'frame')


def _op(cx, op, dst, left, right):
    cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def _expand(tile, dst):
    if tile.shape[2] != dst.shape[2]:
        tile = tile.broadcast(2, dst.shape[2])
    if tile.shape[3] != dst.shape[3]:
        tile = tile.broadcast(3, dst.shape[3])
    return tile


def _execute(tiles, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        if op in ('put', 'equal', 'gt'):
            dst = _conv._view(tiles, dest)
            src = _conv._view(tiles, left)
            rhs = _conv._view(tiles, right)
            if op == 'put':
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=_expand(rhs.view(nl.uint32), dst))
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=_expand(rhs, dst),
                                   op=nl.equal if op == 'equal' else nl.greater, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def _compare(cx, left, right, *, equal=False):
    """Compare little-endian base-65536 digits, with a signed most significant digit."""
    same = cx.temp(*left.shape)
    _op(cx, 'equal', same, left, right)
    result = cx.temp(left.shape[0], 1)
    if equal:
        cx.issue('min_cols', result, same)
    else:
        greater = cx.temp(*left.shape)
        _op(cx, 'gt', greater, left, right)
        cx.issue('copy', result, greater.cols(0))
        for digit in range(1, 4):
            cx.issue('mul', result, result, same.cols(digit))
            cx.issue('add', result, result, greater.cols(digit))
        cx.release(greater)
    cx.release(same)
    return result


def _generation(cx, old, reset):
    result = cx.temp(1, 4, nl.int32)
    carry = reset
    for digit in range(4):
        part = result.cols(digit)
        cx.issue('add', part, old.cols(digit), carry)
        if digit < 3:
            carry = cx.temp(1, 1, nl.int32)
            cx.issue('ge', carry, part, 65536)
            cx.issue('mask_bits', part, part, 65535)
    return result


def _retain(cx, old, keep, *, tag=False):
    result = cx.temp(*old.shape, cx.dtypes[old.slot])
    cx.issue('fill', result, result, 65535 if tag else 0)
    if tag:
        cx.issue('fill', result.cols(3), result.cols(3), -1)
    _op(cx, 'put', result, old, keep)
    return result


def _runs(slots, ids):
    start = 0
    for end in range(1, len(slots) + 1):
        if end == len(slots) or slots[end] != slots[end - 1] + 1 or ids[end] != ids[end - 1] + 1:
            yield slots[start], ids[start], end - start
            start = end


def emit(cx, objects):
    fields = cx.fields
    reset = fields['reset']
    keep = cx.binary('lt', reset, 1)
    generation = _generation(cx, fields['generation'], reset)
    frame = _retain(cx, fields['frame'], keep, tag=True)
    pending = _retain(cx, fields['pending_frame'], keep, tag=True)
    accept = _compare(cx, fields['source_generation'], generation, equal=True)
    for previous in (frame, pending):
        newer = _compare(cx, fields['source_frame'], previous)
        cx.issue('mul', accept, accept, newer)
        cx.release(newer)
    _op(cx, 'put', pending, fields['source_frame'], accept)
    candidate = pending.rows(0, 1)
    updated = _compare(cx, candidate, frame)
    aligned = _compare(cx, pending, candidate, equal=True)
    groups = tuple(source_groups(objects))
    for column, _, _ in groups:
        for index in (column, column + 1):
            cx.issue('mul', updated, updated, aligned.rows(index, 1))
    _op(cx, 'put', frame, candidate, updated)
    front = _retain(cx, fields['front'], keep)
    flipped = cx.temp(1, 1, nl.int32)
    cx.issue('lt', flipped, front, 1)
    _op(cx, 'put', front, flipped, updated)
    write_one = cx.binary('mul', updated, front)
    write_zero = cx.binary('sub', updated, write_one)
    bit = cx.temp(1, 1, nl.int32)
    cx.issue('copy', bit, updated)
    outputs = dict(generation=generation, frame=frame, front=front, pending_frame=pending, updated=bit)
    for offset, name in enumerate(('time', 'xpos', 'xmat')):
        staged = _retain(cx, fields['pending_' + name], keep)
        if name == 'time':
            _op(cx, 'put', staged, fields[name], accept.rows(0, 1))
        else:
            for column, slots, ids in groups:
                index = column + offset - 1
                source = fields[SOURCES[index]]
                for slot, model_id, count in _runs(slots, ids):
                    _op(cx, 'put', staged.rows(slot, count), source.rows(model_id, count), accept.rows(index, 1))
        buffer = _retain(cx, fields['buffer_' + name], keep)
        rows = staged.shape[0]
        first, second = buffer.rows(0, rows), buffer.rows(rows, rows)
        _op(cx, 'put', first, staged, write_zero)
        _op(cx, 'put', second, staged, write_one)
        visible = cx.temp(*staged.shape)
        cx.issue('copy', visible, first)
        _op(cx, 'put', visible, second, front)
        outputs['pending_' + name] = staged
        outputs['buffer_' + name] = buffer
        outputs['render_' + name] = visible
    return outputs


def _pack(value):
    words = value.astype('<i8', copy=False).reshape(-1, 1).view('<u2')
    digits = words.astype(np.int32)
    digits[:, 3] = words[:, 3].view('<i2')
    return digits


@dataclass
class PoseKernel(_conv.Kernel):
    objects: tuple = ()

    def batches(self, data):
        if data.objects != self.objects or data.time.dtype != np.float32:
            raise ValueError('expected matching scene objects and float32 exchange')
        data.validate_reset()
        size = 128 * self.G
        for start in range(0, len(data.time), size):
            indices = np.arange(start, start + size)
            indices[indices >= len(data.time)] = 0
            args = []
            for name, shape, dtype in zip(self.reads, self.shapes, self.dtypes, strict=True):
                value = getattr(data, name)[indices]
                if name in _TAGS:
                    value = _pack(value)
                if not value.size:
                    value = np.zeros(shape, dtype)
                args.append(np.ascontiguousarray(value, dtype=dtype).reshape(shape))
            yield tuple(args)

    def run(self, data, launch):
        batches = [launch(*args) for args in self.batches(data)]
        outputs = []
        for index, name in enumerate(self.writes):
            template = data.reset if name == 'updated' else getattr(data, name.replace('render_', 'pending_'))
            if not template.size:
                outputs.append(np.empty_like(template))
                continue
            values = np.concatenate([batch[index] for batch in batches])
            if name in _TAGS:
                values = values.astype('<u2').view('<i8')
            shape = (-1, *template.shape[1:])
            outputs.append(values.reshape(shape)[:len(data.time)].astype(template.dtype, copy=False))
        return data.commit(outputs)

    def simulate(self, data):
        return self.run(data, self.simulate_batch)


def build(m: Model, G=1, *, keys=None) -> _conv.Kernel:
    objects = scene_objects(m, keys)
    return m.cache((__name__, G, objects), lambda: _build(m, G, objects))


def _build(model, group, objects):
    cx = _conv.Context(group)
    counts = (model.nbody, model.ngeom, model.ncam)
    rows = max(1, len(objects))
    shapes = [(1, 1)] + [(max(1, count), width) for count in counts for width in (3, 9)]
    shapes += [(len(SOURCES), 4)] * 2 + [(1, 1), (1, 4), (1, 4), (1, 1)]
    shapes += [(2, 1), (2 * rows, 3), (2 * rows, 9), (len(SOURCES), 4), (1, 1), (rows, 3), (rows, 9)]
    for name, shape in zip(BINDING.reads, shapes, strict=True):
        integer = name in _TAGS or name in ('front', 'reset')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    outputs = emit(cx, objects)
    targets = tuple(outputs[name].slot for name in BINDING.writes)
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(time, xpos, xmat, geom_xpos, geom_xmat, cam_xpos, cam_xmat, source_frame, source_generation,
               reset, generation, frame, front, buffer_time, buffer_xpos, buffer_xmat, pending_frame,
               pending_time, pending_xpos, pending_xmat):
        args = (time, xpos, xmat, geom_xpos, geom_xmat, cam_xpos, cam_xmat, source_frame, source_generation,
                reset, generation, frame, front, buffer_time, buffer_xpos, buffer_xmat, pending_frame,
                pending_time, pending_xpos, pending_xmat)
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(sizes)]
        for num, arg in enumerate(args):
            nisa.dma_copy(dst=tiles[num], src=arg)
        _execute(tiles, ops)
        results = tuple(nl.ndarray(sizes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=tiles[target])
        return results

    cx.instructions['DMA'] = len(shapes) + len(targets)
    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(shapes)])
    return PoseKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                      kernel, sizes[:len(shapes)], inputs, objects=objects)
