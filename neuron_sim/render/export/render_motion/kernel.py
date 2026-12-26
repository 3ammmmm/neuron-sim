"""Identity-based two-frame projection for packed renderer views."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class MotionSpec(NamedTuple):
    cameras: int
    current: int
    previous: int
    points: int


class RenderMotion(NamedTuple):
    previous_slot: np.ndarray
    current_xy: np.ndarray
    previous_xy: np.ndarray
    displacement: np.ndarray
    history_valid: np.ndarray


BINDING = Binding('render_motion',
                  ('current_id', 'current_transform', 'current_count', 'current_clip', 'current_camera',
                   'previous_id', 'previous_transform', 'previous_count', 'previous_clip', 'previous_camera',
                   'local_points', 'reset'), RenderMotion._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(current, previous, local_points, reset=False):
    """Bind packed float32 frames with unique active int32 IDs per view."""
    envs, cameras, size = current.instance_id.shape
    views = (envs, cameras)
    reset = np.broadcast_to(np.asarray(reset, bool), (envs,))
    points = np.asarray(local_points, np.float32)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError('expected local samples ending in (points, 3)')
    samples = points.shape[-2]
    points = np.broadcast_to(points, (*views, size, samples, 3))
    spec = MotionSpec(*(max(1, dim) for dim in (cameras, size, previous.instance_id.shape[2], samples)))
    slots = (envs, spec.cameras, spec.current)
    shape = (*slots, spec.points)

    def pad(array, physical):
        return array if array.shape == physical else np.zeros(physical, array.dtype)

    def fields(frame, capacity):
        ids, transform, count, clip, camera = frame
        if (ids.shape[:2] != views or transform.shape[:-2] != ids.shape or transform.shape[-2:] not in ((3, 4), (4, 4))
                or clip.shape != (*views, 4, 4) or camera.shape != views or count.shape != views
                or ((count < 0) | (count > ids.shape[2])).any()):
            raise ValueError('invalid packed frame shapes or counts')
        if transform.dtype != np.float32 or clip.dtype != np.float32:
            raise ValueError('expected float32 matrices')
        for field in (ids, count, camera):
            if field.dtype.kind not in 'iu' or (field > 2147483647).any() or (field < -2147483648).any():
                raise ValueError('expected int32 IDs and counts')
        physical = (envs, spec.cameras)
        return (pad(ids, (*physical, capacity)), pad(transform[..., :3, :], (*physical, capacity, 3, 4)),
                pad(count, physical), pad(clip, (*physical, 4, 4)), pad(camera, physical))

    data = _Data(envs, np.float32, *fields(current, spec.current), *fields(previous, spec.previous),
                 pad(points, (*shape, 3)), reset,
                 np.empty(slots, np.int32), *(np.empty((*shape, 2), np.float32) for _ in range(3)),
                 np.empty(shape, bool))
    for env in range(envs):
        for camera in range(cameras):
            view = env, camera
            for frame in (current, previous):
                active = frame.instance_id[view][:frame.count[view]]
                if (active < 0).any():
                    raise ValueError('active instance IDs must be nonnegative')
                if (not reset[env] and current.camera_id[view] == previous.camera_id[view]
                        and len(set(active)) != len(active)):
                    raise ValueError('duplicate active instance ID')
    return spec, data


def _execute(tiles, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(tiles, dest)
        src = _conv._view(tiles, left)
        if op == 'expand':
            groups, rows, width = src.shape[1:]
            copies = dst.shape[2] // rows
            source = tiles[left[0]].reshape((128, groups, rows, 1, width))
            target = tiles[dest[0]].reshape((128, groups, rows, copies, width))
            nisa.tensor_copy(dst=target, src=source.broadcast(3, copies), engine=nisa.vector_engine)
        elif op == 'xor':
            other = _conv._view(tiles, right)
            if other.shape[2] == 1:
                other = other.broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.bitwise_xor, engine=nisa.vector_engine)
        elif op == 'zero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=0, engine=nisa.vector_engine)
        elif op == 'write':
            predicate = _conv._view(tiles, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(2, dst.shape[2]), predicate=predicate)
        elif op == 'inside':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(tiles, right), op=nl.less_equal,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def _op(cx, op, dst, src, other=None):
    cx.ops.append((op, dst.ref(), src.ref(), None if other is None else other.ref()))
    cx.instructions['Vector'] += 1


def _expand(cx, source, copies):
    result = cx.temp(source.shape[0] * copies, source.shape[1])
    _op(cx, 'expand', result, source)
    return result


def _equal(cx, left, right):
    bits = cx.temp(*left.shape, nl.int32)
    result = cx.temp(*left.shape)
    _op(cx, 'xor', bits, left, right)
    _op(cx, 'zero', result, bits)
    cx.release(bits)
    return result


def _claim(cx, spec):
    fields = cx.fields
    size = spec.current
    slots = fields['previous_slot']
    active = cx.temp(*slots.shape)
    history = cx.temp(spec.cameras * size, 12)
    ordinal = cx.temp(1, 1, nl.int32)
    cx.issue('fill', slots, slots, -1)
    cx.issue('fill', history, history, 0.)
    continuity = _equal(cx, fields['current_camera'], fields['previous_camera'])
    keep = cx.binary('lt', fields['reset'], 1)
    cx.issue('mul_rows', continuity, continuity, keep)
    cx.release(keep)
    for camera in range(spec.cameras):
        start = camera * size
        live = active.rows(start, size)
        for index in range(size):
            cx.issue('ge', live.rows(index, 1), fields['current_count'].rows(camera, 1), index + 1)
        eligible = cx.binary('mul_rows', live, continuity.rows(camera, 1))
        for index in range(spec.previous):
            source = camera * spec.previous + index
            match = _equal(cx, fields['current_id'].rows(start, size), fields['previous_id'].rows(source, 1))
            present = cx.binary('ge', fields['previous_count'].rows(camera, 1), index + 1)
            cx.issue('mul_rows', match, match, present)
            cx.issue('mul', match, match, eligible)
            cx.issue('fill', ordinal, ordinal, index)
            _op(cx, 'write', slots.rows(start, size), ordinal, match)
            _op(cx, 'write', history.rows(start, size), fields['previous_transform'].rows(source, 1), match)
            _math._release(cx, match, present)
        cx.release(eligible)
    _math._release(cx, continuity, ordinal)
    return active, history


def _transform(cx, matrix, copies, points, rows):
    expanded = _expand(cx, matrix, copies)
    result = cx.temp(points.shape[0], rows)
    for axis in range(rows):
        row = expanded.cols(4 * axis, 4)
        dot = _math.emit_dot3(cx, row, points)
        cx.issue('add', result.cols(axis), dot, row.cols(3))
        cx.release(dot)
    cx.release(expanded)
    return result


def _project(cx, spec, matrix, camera, enabled, screen):
    world = _transform(cx, matrix, spec.points, cx.fields['local_points'], 3)
    coords = _transform(cx, camera, spec.current * spec.points, world, 4)
    cx.release(world)
    weight = coords.cols(3)
    valid = _expand(cx, enabled, spec.points)
    test = cx.binary('fill', weight, 0.)
    cx.issue('greater', test, weight, test)
    cx.issue('mul', valid, valid, test)
    for axis in range(3):
        magnitude = cx.binary('abs', coords.cols(axis))
        _op(cx, 'inside', test, magnitude, weight)
        cx.issue('mul', valid, valid, test)
        cx.release(magnitude)
    inverse = emit_recip_or(cx, weight, valid, 0.)
    cx.issue('fill', screen, screen, 0.)
    for axis, scale in enumerate((.5, -.5)):
        cx.issue('mul', test, coords.cols(axis), inverse)
        cx.issue('scale', test, test, scale)
        cx.issue('offset', test, test, .5)
        cx.issue('copy_if', screen.cols(axis), test, valid)
    _math._release(cx, test, inverse, coords)
    return valid


def emit(cx, spec):
    fields = cx.fields
    active, history = _claim(cx, spec)
    now, then = fields['current_xy'], fields['previous_xy']
    valid = _project(cx, spec, fields['current_transform'], fields['current_clip'], active, now)
    cx.issue('ge', active, fields['previous_slot'], 0)
    old_valid = _project(cx, spec, history, fields['previous_clip'], active, then)
    cx.issue('mul', valid, valid, old_valid)
    cx.issue('copy', fields['history_valid'], valid)
    delta = cx.binary('sub', now, then)
    motion = fields['displacement']
    cx.issue('fill', motion, motion, 0.)
    for axis in range(2):
        cx.issue('copy_if', motion.cols(axis), delta.cols(axis), valid)
    _math._release(cx, delta, valid, old_valid, history, active)


def build(m: MotionSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    views = m.cameras
    slots = views * m.current
    samples = slots * m.points

    def frame(size):
        return ((views * size, 1), (views * size, 12), (views, 1), (views, 16), (views, 1))

    layout = (*frame(m.current), *frame(m.previous), (samples, 3), (1, 1), (slots, 1),
              (samples, 2), (samples, 2), (samples, 2), (samples, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if shape[1] == 1 else nl.float32)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout)

    @nki.jit
    def kernel(current_id, current_transform, current_count, current_clip, current_camera,
               previous_id, previous_transform, previous_count, previous_clip, previous_camera, local_points, reset):
        inputs = (current_id, current_transform, current_count, current_clip, current_camera,
                  previous_id, previous_transform, previous_count, previous_clip, previous_camera, local_points, reset)
        tiles = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num in range(12):
            nisa.dma_copy(dst=tiles[num], src=inputs[num])
        _execute(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in range(12, 17))
        for num in range(5):
            nisa.dma_copy(dst=outputs[num], src=tiles[12 + num])
        return outputs

    inputs = tuple(np.int32 if width == 1 else np.float32 for _, width in layout[:12])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:12], inputs)


def render_motion(current, previous, local_points, reset=False):
    spec, data = bind(current, previous, local_points, reset)
    result = build(spec).simulate(data)
    _, cameras, size = current.instance_id.shape
    samples = np.shape(local_points)[-2]
    return RenderMotion(result.previous_slot[:, :cameras, :size],
                        *(getattr(result, name)[:, :cameras, :size, :samples] for name in BINDING.writes[1:]))
