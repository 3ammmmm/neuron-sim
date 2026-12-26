"""Per-camera conservative AABB culling and stable, whole-record compaction."""

from dataclasses import dataclass
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class


class RenderVisibility(NamedTuple):
    world_aabb: np.ndarray
    visible: np.ndarray
    instance_id: np.ndarray
    transform: np.ndarray
    count: np.ndarray


BINDING = Binding('render_visibility', ('source_transform', 'local_aabb', 'world_to_clip', 'source_id',
                                        'instance_layer', 'camera_layer', 'enabled'), RenderVisibility._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class VisibilitySpec:
    instances: int
    cameras: int
    rows: int


def bind(transform, local_aabb, world_to_clip, instance_id, instance_layer, camera_layer, enabled):
    """Bind float32 geometry and 64-bit layer masks; empty axes use a disabled physical lane.

    Each layer mask is split into two int32 words, so every bit of a signed or unsigned
    64-bit mask takes part in the layer test, as in the reference.
    """
    transform = np.asarray(transform)
    envs, instances, rows, columns = transform.shape
    if transform.dtype != np.float32 or rows not in (3, 4) or columns != 4:
        raise ValueError('expected float32 affine transforms with 3 or 4 rows and 4 columns')
    clip = np.asarray(world_to_clip, np.float32)
    if clip.ndim != 4 or clip.shape[0] != envs or clip.shape[2:] != (4, 4):
        raise ValueError('world_to_clip must have shape (env, camera, 4, 4)')
    cameras = clip.shape[1]

    def field(value, dtype, size, *tail):
        array = np.broadcast_to(np.asarray(value).astype(dtype, copy=False), (envs, size, *tail))
        return array if size else np.zeros((envs, 1, *tail), dtype)

    def layers(value, size):
        array = np.asarray(value)
        if array.dtype.kind not in 'iub':
            raise TypeError('expected integer layer masks of at most 64 bits')
        if not size:
            return np.zeros((envs, 1, 2), np.int32)
        masks = np.ascontiguousarray(np.broadcast_to(array.astype(np.uint64), (envs, size)))
        return masks.view(np.int32).reshape(envs, size, 2)

    model = VisibilitySpec(max(instances, 1), max(cameras, 1), rows)
    packed = (envs, model.cameras, model.instances)
    data = _Data(envs, np.float32, field(transform, np.float32, instances, rows, 4),
                 field(local_aabb, np.float32, instances, 6), field(clip, np.float32, cameras, 4, 4),
                 field(instance_id, np.int32, instances), layers(instance_layer, instances),
                 layers(camera_layer, cameras), field(enabled, bool, instances),
                 np.empty((envs, model.instances, 6), np.float32), np.empty(packed, bool), np.empty(packed, np.int32),
                 np.empty((*packed, rows, 4), np.float32), np.empty(packed[:2], np.int32))
    return model, data


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op == 'repeat':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif op == 'layers':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=nl.bitwise_and, engine=nisa.vector_engine)
        elif op == 'either':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.bitwise_or,
                               engine=nisa.vector_engine)
        elif op == 'nonzero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.not_equal, operand0=0, engine=nisa.vector_engine)
        elif op == 'inside':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.greater_equal,
                               engine=nisa.vector_engine)
        elif op == 'prefix':
            ones = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.tensor_tensor_scan(dst=dst[:, group, :, 0], data0=ones[:, group, :, 0],
                                        data1=src[:, group, :, 0], initial=0., op0=nl.multiply, op1=nl.add)
        elif op == 'match':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right).broadcast(2, dst.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif op == 'write':
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(2, dst.shape[2]),
                                        predicate=_conv._view(slots, right).broadcast(3, dst.shape[3]))
        else:
            _conv.execute_ops(slots, (instruction,))


def _op(cx, op, dst, src, other=None):
    cx.ops.append((op, dst.ref(), src.ref(), None if other is None else other.ref()))
    cx.instructions['Vector'] += cx.G if op == 'prefix' else 1


def _bounds(cx):
    fields = cx.fields
    local, world = fields['local_aabb'], fields['world_aabb']
    for axis in range(3):
        row = fields['source_transform'].cols(4 * axis, 4)
        center = _math.emit_dot3(cx, row, local)
        cx.issue('add', world.cols(axis), center, row.cols(3))
        absolute = cx.binary('abs', row.cols(0, 3))
        extent = _math.emit_dot3(cx, absolute, local.cols(3, 3))
        cx.issue('copy', world.cols(axis + 3), extent)
        _math._release(cx, center, absolute, extent)


def _cull(cx, camera, mask):
    fields = cx.fields
    count = mask.shape[0]
    layers = cx.temp(count, 2, nl.int32)
    _op(cx, 'layers', layers, fields['instance_layer'], fields['camera_layer'].rows(camera, 1))
    _op(cx, 'either', layers.cols(0), layers.cols(0), layers.cols(1))
    _op(cx, 'nonzero', mask, layers.cols(0))
    cx.issue('mul', mask, mask, fields['enabled'])
    cx.release(layers)
    clip = fields['world_to_clip'].rows(camera, 1)
    world = fields['world_aabb']
    plane = cx.temp(count, 4)
    for axis in range(3):
        for sign in ('sub', 'add'):
            coeff = cx.binary(sign, clip.cols(12, 4), clip.cols(4 * axis, 4))
            _op(cx, 'repeat', plane, coeff)
            distance = _math.emit_dot3(cx, plane, world)
            cx.issue('add', distance, distance, plane.cols(3))
            normal = cx.binary('abs', plane.cols(0, 3))
            radius = _math.emit_dot3(cx, normal, world.cols(3, 3))
            cx.issue('neg', radius, radius)
            _op(cx, 'inside', distance, distance, radius)
            cx.issue('mul', mask, mask, distance)
            _math._release(cx, coeff, distance, normal, radius)
    cx.release(plane)


def emit(cx, model):
    """Use one-based scan ranks, reserving rank zero for rejected records."""
    _bounds(cx)
    fields = cx.fields
    size = model.instances
    ones, ordinal, mask, rank = (cx.temp(size, 1) for _ in range(4))
    match = cx.temp(size, 1, nl.uint32)
    cx.issue('fill', ones, ones, 1.)
    _op(cx, 'prefix', ordinal, ones, ones)
    for name, value in (('instance_id', -1), ('transform', 0.)):
        cx.issue('fill', fields[name], fields[name], value)
    for camera in range(model.cameras):
        start = camera * size
        _cull(cx, camera, mask)
        cx.issue('copy', fields['visible'].rows(start, size), mask)
        _op(cx, 'prefix', rank, mask, ones)
        cx.issue('copy', fields['count'].rows(camera, 1), rank.rows(size - 1, 1))
        cx.issue('mul', rank, rank, mask)
        for source in range(size):
            _op(cx, 'match', match, ordinal, rank.rows(source, 1))
            for name, target in (('source_id', 'instance_id'), ('source_transform', 'transform')):
                _op(cx, 'write', fields[target].rows(start, size), fields[name].rows(source, 1), match)
    _math._release(cx, ones, ordinal, mask, rank, match)


def build(m: VisibilitySpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    size, cameras, width = m.instances, m.cameras, m.rows * 4
    slots = size * cameras
    layout = ((size, width), (size, 6), (cameras, 16), (size, 1), (size, 2), (cameras, 2), (size, 1),
              (size, 6), (slots, 1), (slots, 1), (slots, width), (cameras, 1))
    words = ('instance_layer', 'camera_layer')
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        dtype = nl.float32 if shape[1] > 1 and name not in words else nl.int32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout)

    @nki.jit
    def kernel(source_transform, local_aabb, world_to_clip, source_id, instance_layer, camera_layer, enabled):
        inputs = (source_transform, local_aabb, world_to_clip, source_id, instance_layer, camera_layer, enabled)
        tiles = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num in range(7):
            nisa.dma_copy(dst=tiles[num], src=inputs[num])
        _execute(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in range(7, 12))
        for num in range(5):
            nisa.dma_copy(dst=outputs[num], src=tiles[7 + num])
        return outputs

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:7], (np.float32,) * 3 + (np.int32,) * 4)


def render_visibility(transform, local_aabb, world_to_clip, instance_id, instance_layer, camera_layer, enabled):
    model, data = bind(transform, local_aabb, world_to_clip, instance_id, instance_layer, camera_layer, enabled)
    frame = build(model).simulate(data)
    instances, cameras = np.shape(transform)[1], np.shape(world_to_clip)[1]
    return RenderVisibility(frame.world_aabb[:, :instances], frame.visible[:, :cameras, :instances],
                            frame.instance_id[:, :cameras, :instances], frame.transform[:, :cameras, :instances],
                            frame.count[:, :cameras])
