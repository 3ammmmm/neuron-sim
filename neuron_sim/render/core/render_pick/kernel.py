"""Runtime pixel queries against resident layered camera images."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('render_pick', ('depth', 'pixel_instance', 'pixel_primitive', 'visible', 'alpha_pass',
                                  'instance_layer', 'camera_layer', 'cam_xpos', 'cam_xmat', 'intrinsics',
                                  'queries', 'near', 'far'), ('instance_id', 'primitive_id', 'valid', 'world_pos'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class PickSpec(NamedTuple):
    cameras: int
    height: int
    width: int
    slots: int
    queries: int


class RenderPick(NamedTuple):
    instance_id: np.ndarray
    primitive_id: np.ndarray
    valid: np.ndarray
    world_pos: np.ndarray


def bind(depth, instance_id, primitive_id, visible, alpha_pass, instance_layer, camera_layer,
         cam_xpos, cam_xmat, intrinsics, queries, near=0, far=np.inf):
    depth, queries = np.asarray(depth), np.asarray(queries)
    if depth.dtype != np.float32 or depth.ndim != 5:
        raise ValueError('expected float32 (E,C,H,W,K) depth')
    views = depth.shape[:2]
    nenv = views[0]
    if queries.ndim != 3 or queries.shape[::2] != (nenv, 3) or queries.dtype.kind not in 'iu':
        raise ValueError('expected integer (E,Q,3) queries')
    spec = PickSpec(*depth.shape[1:], queries.shape[1])

    def camera(value, *tail):
        return np.broadcast_to(np.asarray(value, np.float32), (*views, *tail))

    def integer(value, shape, signed=False):
        array = np.asarray(value)
        if array.dtype.kind not in ('i' if signed else 'iub'):
            raise TypeError('expected integer IDs or layer masks')
        if array.size and (int(array.min()) < -(2**31) or int(array.max()) >= 2**(31 if signed else 32)):
            raise ValueError('expected 32-bit IDs or layer masks')
        return np.broadcast_to(array.astype(np.int32, copy=False), shape)

    calibration = camera(intrinsics, 4)
    if not np.isfinite(calibration).all() or not (calibration[..., :2] > 0).all():
        raise ValueError('expected finite intrinsics and positive focal lengths')
    packed = queries.astype(np.int32)
    packed[packed != queries] = -1
    shape = queries.shape[:2]
    data = _Data(nenv, np.float32, depth, integer(instance_id, depth.shape, True),
                 integer(primitive_id, depth.shape, True), np.broadcast_to(np.asarray(visible, bool), depth.shape),
                 np.broadcast_to(np.asarray(alpha_pass, bool), depth.shape), integer(instance_layer, depth.shape),
                 integer(camera_layer, views), camera(cam_xpos, 3), camera(cam_xmat, 3, 3), calibration,
                 packed, camera(near), camera(far), np.full(shape, -1, np.int32), np.full(shape, -1, np.int32),
                 np.zeros(shape, bool), np.zeros((*shape, 3), np.float32))
    return spec, data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind == 'gather':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :], indices=indices[:, group, :, :])
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'difference':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.subtract,
                               engine=nisa.gpsimd_engine)
        elif kind in ('bits', 'equal', 'differs', 'lte'):
            func = {'bits': nl.bitwise_and, 'equal': nl.equal, 'differs': nl.not_equal, 'lte': nl.less_equal}[kind]
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _custom(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), None if arg is None else arg.ref()))
    engine = {'finite': 'Scalar', 'gather': 'GpSimd', 'difference': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'gather' else 1
    return dst


def _gather(cx, address, width, names):
    count = address.shape[0]
    base = cx.binary('scale', address, float(width))
    indices = cx.temp(count, width, nl.uint32)
    for column in range(width):
        cx.issue('offset', indices.cols(column), base, float(column))
    cx.release(base)
    values = []
    for name in names:
        source = cx.fields[name]
        target = cx.temp(count, width, cx.dtypes[source.slot])
        values.append(_custom(cx, 'gather', target, source, indices))
    cx.release(indices)
    return values


def _pick_layer(cx, pixels, camera, inside, best, ids, faces):
    depth, instance, primitive, visible, alpha, layers = pixels
    mask, near, far = camera
    shape = depth.shape
    eligible = _custom(cx, 'finite', cx.temp(*shape), depth)

    def require(test):
        cx.issue('mul', eligible, eligible, test)
        cx.release(test)

    for flag in (visible, alpha):
        cx.issue('mul', eligible, eligible, flag)
    common = _custom(cx, 'bits', cx.temp(*shape, nl.int32), layers, mask)
    zero = cx.binary('fill', depth, 0.)
    # The shared layer bits become a 0/1 value before they gate anything: as a copy predicate the bit pattern of a
    # mask that keeps only bit 31 is -0.0, which Trainium reads as false.
    shared = _custom(cx, 'differs', cx.temp(*shape), common, zero)
    cx.release(common)
    cx.issue('mul', shared, shared, inside)
    require(shared)
    for identity in (instance, primitive):
        require(cx.binary('ge', identity, 0.))
    require(cx.binary('greater', depth, zero))
    require(_custom(cx, 'lte', cx.temp(*shape), near, depth))
    require(_custom(cx, 'lte', cx.temp(*shape), depth, far))

    def difference(candidate, current):
        return _custom(cx, 'difference', cx.temp(*shape, nl.int32), candidate, current)

    id_delta = difference(instance, ids)
    smaller = cx.binary('lt', id_delta, 0.)
    tied = _custom(cx, 'equal', cx.temp(*shape), id_delta, zero)
    face_delta = difference(primitive, faces)
    earlier = cx.binary('lt', face_delta, 0.)
    cx.issue('mul', tied, tied, earlier)
    cx.issue('add', smaller, smaller, tied)
    same_depth = _custom(cx, 'equal', cx.temp(*shape), depth, best)
    closer = cx.binary('greater', best, depth)
    cx.issue('mul', same_depth, same_depth, smaller)
    cx.issue('add', closer, closer, same_depth)
    require(closer)
    for dst, src in ((best, depth), (ids, instance), (faces, primitive)):
        cx.issue('copy_if', dst, src, eligible)
    for tile in (eligible, zero, id_delta, face_delta, smaller, tied, earlier, same_depth):
        cx.release(tile)


def emit(cx, model):
    cameras, height, width, slots, count = model
    fields = cx.fields
    camera, col, row = (fields['queries'].cols(axis) for axis in range(3))
    inside = cx.binary('fill', camera, 1.)
    for coord, limit in ((camera, cameras), (col, width), (row, height)):
        for op, bound in (('ge', 0.), ('lt', float(limit))):
            test = cx.binary(op, coord, bound)
            cx.issue('mul', inside, inside, test)
            cx.release(test)
    view = cx.binary('mul', camera, inside)
    pixel = cx.binary('scale', view, float(height))
    cx.issue('add', pixel, pixel, row)
    cx.issue('scale', pixel, pixel, float(width))
    cx.issue('add', pixel, pixel, col)
    cx.issue('mul', pixel, pixel, inside)
    pixels = _gather(cx, pixel, slots, BINDING.reads[:6])
    limits = _gather(cx, view, 1, ('camera_layer', 'near', 'far'))
    ids, faces, valid, world = (fields[name] for name in BINDING.writes)
    for output in (ids, faces):
        cx.issue('fill', output, output, -1)
    best = cx.binary('fill', view, float('inf'))
    for layer in range(slots):
        _pick_layer(cx, [tile.cols(layer) for tile in pixels], limits, inside, best, ids, faces)
    for tile in (*pixels, *limits, inside, pixel):
        cx.release(tile)
    hit = cx.binary('ge', ids, 0.)
    cx.issue('copy', valid, hit)
    calibration, = _gather(cx, view, 4, ('intrinsics',))
    origin, = _gather(cx, view, 3, ('cam_xpos',))
    rotation, = _gather(cx, view, 9, ('cam_xmat',))
    right = cx.binary('offset', col, .5)
    cx.issue('sub', right, right, calibration.cols(2))
    up = cx.binary('sub', calibration.cols(3), row)
    cx.issue('offset', up, up, -.5)
    distance = cx.select(hit, best, 0.)
    local = cx.temp(count, 3)
    for axis, offset in enumerate((right, up)):
        ratio = prim_recip.emit_div(cx, offset, calibration.cols(axis))
        cx.issue('mul', local.cols(axis), ratio, distance)
        cx.release(ratio)
    cx.issue('neg', local.cols(2), distance)
    rotated = _math.emit_mat_vec(cx, rotation, local)
    cx.issue('add', rotated, rotated, origin)
    cx.issue('fill', world, world, 0.)
    for axis in range(3):
        cx.issue('copy_if', world.cols(axis), rotated.cols(axis), hit)
    for tile in (view, best, hit, calibration, origin, rotation, right, up, distance, local, rotated):
        cx.release(tile)


def build(m: PickSpec, G=1) -> _conv.Kernel:
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    cameras, height, width, slots, count = m
    cx = _conv.Context(G)
    sizes = ([(1, cameras * height * width * slots)] * 6 + [(1, cameras * size) for size in (1, 3, 9, 4)]
             + [(count, 3), (1, cameras), (1, cameras)] + [(count, 1)] * 3 + [(count, 3)])
    types = (np.float32,) + (np.int32,) * 6 + (np.float32,) * 3 + (np.int32, np.float32, np.float32)
    for name, size, dtype in zip(BINDING.reads + BINDING.writes, sizes, types + (np.int32,) * 3 + (np.float32,),
                                 strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(depth, instance, primitive, visible, alpha, layers, mask, origin, rotation, intrinsics,
               queries, near, far):
        inputs = (depth, instance, primitive, visible, alpha, layers, mask, origin, rotation, intrinsics, queries,
                  near, far)
        tiles = [nl.ndarray(shapes[num], dtypes[num], buffer=nl.sbuf) for num in range(len(shapes))]
        for num in range(13):
            nisa.dma_copy(dst=tiles[num], src=inputs[num])
        _execute(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm) for num in range(13, 17))
        for num in range(4):
            nisa.dma_copy(dst=outputs[num], src=tiles[13 + num])
        return outputs

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:13], types)


def render_pick(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    if data.nenv and min(spec):
        data = build(spec).simulate(data)
    return RenderPick(*(getattr(data, name) for name in BINDING.writes))
