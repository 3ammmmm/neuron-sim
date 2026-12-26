"""Runtime layer intersections and stable per-camera and per-light lists."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_light_links', ('instance_id', 'instance_layer', 'camera_layer', 'light_layer',
                                        'cast_shadow', 'receive_light', 'enabled', 'light_active', 'camera_visible'),
                  ('mask', 'packed_id', 'source_offset', 'count'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class LinkSpec(NamedTuple):
    instances: int
    cameras: int
    lights: int


class InstanceSet(NamedTuple):
    mask: np.ndarray
    instance_id: np.ndarray
    source_offset: np.ndarray
    count: np.ndarray


class RenderLightLinks(NamedTuple):
    visible: InstanceSet
    receivers: InstanceSet
    casters: InstanceSet


def bind(instance_id, instance_layer, camera_layer, light_layer, cast_shadow, receive_light,
         *, enabled=True, light_active=True, camera_visible=True):
    ids = np.asarray(instance_id, np.int32)
    nenv, instances = ids.shape
    cameras, lights = np.shape(camera_layer)[-1], np.shape(light_layer)[-1]
    spec = LinkSpec(instances, cameras, lights)

    def field(value, *tail, dtype=bool):
        array = np.broadcast_to(np.asarray(value, dtype), (nenv, *tail))
        if 0 in tail:
            return np.zeros((nenv, *(max(1, dim) for dim in tail)), dtype)
        return array

    def words(value, width):
        array = np.ascontiguousarray(field(value, width, dtype=np.uint64))
        return array.view(np.int32).reshape(nenv, max(1, width), 2).swapaxes(1, 2)

    rows = max(1, cameras) + 2 * max(1, lights)
    shape = (nenv, rows, max(1, instances))
    return spec, _Data(nenv, np.float32, field(ids, instances, dtype=np.int32), words(instance_layer, instances),
                       words(camera_layer, cameras), words(light_layer, lights), field(cast_shadow, instances),
                       field(receive_light, instances), field(enabled, instances), field(light_active, lights),
                       field(camera_visible, cameras, instances),
                       np.empty(shape, bool), np.empty(shape, np.int32), np.empty(shape, np.int32),
                       np.empty(shape[:2], np.int32))


def unpack(spec, data):
    def group(start, size):
        rows = slice(start, start + size)
        return InstanceSet(*(value[:, rows, :spec.instances] for value in
                             (data.mask, data.packed_id, data.source_offset)), data.count[:, rows])

    first = max(1, spec.cameras)
    return RenderLightLinks(group(0, spec.cameras), group(first, spec.lights),
                            group(first + max(1, spec.lights), spec.lights))


def emit(cx, spec):
    """Invert each inclusive prefix by binary lifting, with one search lane per output slot."""
    width, cameras, lights = spec
    fields = cx.fields

    def issue(op, dest, left, right=None):
        cx.ops.append((op, dest.ref(), left.ref(), right.ref() if isinstance(right, _conv.Tile) else right))
        if op in ('ordinal', 'lookup'):
            cx.instructions['GpSimd'] += cx.G
        else:
            cx.instructions['Vector'] += cx.G if op == 'prefix' else 1

    def row(dtype=nl.float32):
        return cx.temp(1, width, dtype)

    ordinal, ones, prefix, lower, candidate, sampled, advance = (row() for _ in range(7))
    address = row(nl.uint32)
    low, high, linked = (row(nl.int32) for _ in range(3))
    issue('ordinal', ordinal, ordinal)
    cx.issue('fill', ones, ones, 1.)

    def pack(index, switch):
        mask = fields['mask'].rows(index, 1)
        offset = fields['source_offset'].rows(index, 1)
        cx.issue('mul', mask, linked, switch)
        issue('prefix', prefix, ones, mask)
        cx.issue('copy', fields['count'].rows(index, 1), prefix.cols(width - 1))
        cx.issue('fill', lower, lower, -1.)
        for bit in reversed(range(width.bit_length())):
            issue('candidate', candidate, lower, 1 << bit)
            cx.issue('copy', address, candidate)
            issue('lookup', sampled, prefix, address)
            issue('advance', advance, sampled, ordinal)
            cx.issue('copy_if', lower, candidate, advance)
        packed = fields['packed_id'].rows(index, 1)
        cx.issue('ge', advance, lower, width - 1)
        issue('candidate', address, lower, 1)
        issue('lookup', packed, fields['instance_id'], address)
        cx.issue('copy', offset, address)
        issue('tail', offset, advance)
        issue('tail', packed, advance)

    for name, size in (('camera_layer', cameras), ('light_layer', lights)):
        for index in range(size):
            for word, dest in enumerate((low, high)):
                issue('intersect', dest, fields['instance_layer'].rows(word, 1), fields[name].rows(word, 1).cols(index))
            issue('union', low, low, high)
            issue('nonzero', linked, low)
            cx.issue('mul', linked, linked, fields['enabled'])
            if name == 'camera_layer':
                pack(index, fields['camera_visible'].rows(index, 1))
            else:
                issue('active', linked, linked, fields['light_active'].cols(index))
                pack(cameras + index, fields['receive_light'])
                pack(cameras + lights + index, fields['cast_shadow'])
    for tile in (ordinal, ones, prefix, lower, candidate, sampled, advance, address, low, high, linked):
        cx.release(tile)


def _execute(slots, ops, groups):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        width = dst.shape[-1]
        if op == 'ordinal':
            for member in range(groups):
                nisa.iota(dst=dst[:, member, 0, :], pattern=[[1, width]])
        elif op == 'prefix':
            mask = _conv._view(slots, right)
            for member in range(groups):
                nisa.tensor_tensor_scan(dst=dst[:, member, 0, :], data0=src[:, member, 0, :],
                                        data1=mask[:, member, 0, :], initial=0., op0=nl.multiply, op1=nl.add)
        elif op == 'lookup':
            indices = _conv._view(slots, right)
            for member in range(groups):
                nisa.nc_n_gather(dst=dst[:, member, 0, :], data=src[:, member, 0, :], indices=indices[:, member, 0, :])
        elif op == 'candidate':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.add, operand0=right, op1=nl.minimum, operand1=width - 1,
                               engine=nisa.vector_engine)
        elif op == 'tail':
            nisa.tensor_copy_predicated(dst=dst, src=-1, predicate=src.view(nl.uint32))
        elif op == 'nonzero':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.not_equal, operand0=0, engine=nisa.vector_engine)
        elif op in ('intersect', 'active', 'union', 'advance'):
            rhs = _conv._view(slots, right)
            if op in ('intersect', 'active'):
                rhs = rhs.broadcast(3, width)
            func = nl.bitwise_and if op == 'intersect' else nl.multiply
            if op == 'union':
                func = nl.bitwise_or
            if op == 'advance':
                func = nl.less_equal
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m: LinkSpec, G=1):
    spec = LinkSpec(*(max(1, size) for size in m))
    width, cameras, lights = spec
    rows = cameras + 2 * lights
    cx = _conv.Context(G)
    sizes = ((1, width), (2, width), (2, cameras), (2, lights), (1, width), (1, width),
             (1, width), (1, lights), (cameras, width), (rows, width), (rows, width), (rows, width), (rows, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32)
    emit(cx, spec)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs_count = len(BINDING.reads)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(instance_id, instance_layer, camera_layer, light_layer, cast_shadow, receive_light,
               enabled, light_active, camera_visible):
        inputs = (instance_id, instance_layer, camera_layer, light_layer, cast_shadow, receive_light,
                  enabled, light_active, camera_visible)
        slots = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, value in enumerate(inputs):
            nisa.dma_copy(dst=slots[num], src=value)
        _execute(slots, ops, G)
        outputs = tuple(nl.ndarray(shapes[slot], nl.int32, buffer=nl.shared_hbm) for slot in targets)
        for num, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[num], src=slots[slot])
        return outputs

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs_count], (np.int32,) * inputs_count)


def render_light_links(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    return unpack(spec, build(spec).simulate(data))
