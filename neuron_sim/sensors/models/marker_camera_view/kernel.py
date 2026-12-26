"""Batched marker observation with partition-local pose selection and indirect depth reads."""

from collections import namedtuple
from dataclasses import dataclass, replace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('marker_camera_view', ('bodies', 'views', 'bodyid', 'camid', 'local_points', 'raster_depth'),
                  ('world', 'camera', 'xy', 'depth', 'valid', 'occluded'))
MarkerCameraView = namedtuple('MarkerCameraView', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Scene:
    bodies: int
    cameras: int
    markers: int
    width: int
    height: int
    raster: bool


def bind(xpos, xmat, cam_xpos, cam_xmat, bodyid, camid, local_points, intrinsics,
         width, height, *, near=0., far=np.inf, raster_depth=None):
    if any(array.dtype != np.float32 for array in (xpos, xmat, cam_xpos, cam_xmat)):
        raise TypeError('expected float32 poses')
    for pos, mat in ((xpos, xmat), (cam_xpos, cam_xmat)):
        if pos.ndim != 3 or pos.shape[0] != xpos.shape[0] or pos.shape[2] != 3 or mat.shape != (*pos.shape, 3):
            raise ValueError('expected batched positions and rotation matrices')
    if any(not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size <= 0 for size in (width, height)):
        raise ValueError('expected positive integer dimensions')
    env, bodies = xpos.shape[:2]
    cameras = cam_xpos.shape[1]
    points = np.asarray(local_points, np.float32)
    if points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError('expected (M,3) or (E,M,3) points')
    shape = (env, points.shape[-2])
    points = np.broadcast_to(points, (*shape, 3))
    ids = [np.broadcast_to(index, shape) for index in (bodyid, camid)]
    if any(index.size and index.dtype.kind not in 'iu' for index in ids):
        raise TypeError('expected integer indices')
    ids = [index.astype(np.float32, copy=False) for index in ids]
    lens = np.asarray(intrinsics, np.float32)
    if lens.shape[-1:] != (4,):
        raise ValueError('expected (fx,fy,cx,cy)')
    lens = np.broadcast_to(lens, (env, cameras, 4))
    near, far = (np.broadcast_to(np.asarray(item, np.float32), (env, cameras)) for item in (near, far))
    if not (np.isfinite(lens).all() and (lens[..., :2] > 0).all() and ((near >= 0) & (near < far)).all()):
        raise ValueError('invalid camera calibration or clip distances')
    scene = Scene(bodies, cameras, shape[1], int(width), int(height), raster_depth is not None)
    if scene.raster and (raster_depth.shape != (env, cameras, height, width) or raster_depth.dtype != np.float32):
        raise ValueError('expected float32 raster_depth (E,C,H,W)')

    def pack(pos, mat, *extra):
        table = np.concatenate((pos, mat.reshape(*pos.shape[:2], 9), *extra), axis=-1)
        return table if table.shape[1] else np.zeros((env, 1, table.shape[2]), np.float32)

    if not cameras or not scene.raster:
        raster_depth = np.zeros((env, 1), np.float32)
    data = _Data(env, np.float32, pack(xpos, xmat), pack(cam_xpos, cam_xmat, lens, near[..., None], far[..., None]),
                 *ids, points, raster_depth, np.empty_like(points), np.empty_like(points),
                 np.empty((*shape, 2), np.float32), np.empty(shape, np.float32),
                 np.empty(shape, bool), np.empty(shape, bool))
    return scene, data


def _all(cx, first, *others):
    result = first
    for item in others:
        result = cx.binary('mul', result, item)
    return result


def _finite(cx, value):
    bits = cx.binary('lt', cx.binary('abs', value), float('inf'))
    if value.shape[1] == 1:
        return bits
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, bits)
    return result


def _mask(cx, mask, value):
    result = cx.binary('fill', value, 0.)
    for col in range(value.shape[1]):
        cx.issue('copy_if', result.cols(col), value.cols(col), mask)
    return result


def _lookup(cx, table, ids):
    width = table.shape[1]
    base = cx.binary('scale', ids, width)
    indices = cx.temp(ids.shape[0], width, nl.uint32)
    for col in range(width):
        cx.issue('offset', indices.cols(col), base, col)
    result = cx.temp(*indices.shape)
    cx.ops.append(('gather', result.ref(), table.ref(), indices.ref()))
    cx.instructions['GpSimd'] += 1
    return result


def _sample(cx, scene, cam, xy, valid):
    pixels = _mask(cx, valid, xy)
    rounded = cx.temp(*pixels.shape, nl.int32)
    cx.issue('copy', rounded, pixels)
    nearest = cx.binary('copy', rounded)
    floor = cx.binary('sub', nearest, cx.binary('greater', nearest, pixels))
    plane = scene.width * scene.height
    offset = cx.binary('add', cx.binary('scale', cam, plane), cx.binary('scale', floor.cols(1), scene.width))
    index = cx.temp(scene.markers, 1, nl.uint32)
    cx.issue('add', index, offset, floor.cols(0))
    base = cx.temp(scene.markers, 1, nl.uint32)
    sample = cx.temp(scene.markers, 1)
    cx.ops.append(('sample', sample.ref(), index.ref(), base.ref()))
    cx.instructions['GpSimd'] += 2
    cx.instructions['DMA'] += scene.markers
    return sample


def emit(cx, scene, bodies, views, bodyid, camid, local_points):
    selected = _all(cx, cx.binary('ge', bodyid, 0), cx.binary('lt', bodyid, scene.bodies),
                    cx.binary('ge', camid, 0), cx.binary('lt', camid, scene.cameras), _finite(cx, local_points))
    cam = cx.select(selected, camid, 0.)
    body = _lookup(cx, bodies, cx.select(selected, bodyid, 0.))
    view = _lookup(cx, views, cam)
    usable = _all(cx, selected, _finite(cx, body), _finite(cx, view.cols(0, 12)))
    pose = _mask(cx, usable, body)
    camera_pose = _mask(cx, usable, view.cols(0, 12))
    rotated = _math.emit_mat_vec(cx, pose.cols(3, 9), _mask(cx, usable, local_points))
    position = cx.binary('add', pose.cols(0, 3), rotated)
    relative = cx.binary('sub', position, camera_pose.cols(0, 3))
    local = _math.emit_mat_t_vec(cx, camera_pose.cols(3, 9), relative)
    finite = cx.binary('mul', usable, _finite(cx, local))
    world = _mask(cx, finite, position)
    camera = _mask(cx, finite, local)
    depth = cx.select(finite, cx.binary('neg', camera.cols(2)), 0.)
    front = cx.binary('lt', camera.cols(2), 0.)
    divisor = cx.select(front, depth, 1.)
    numerator = cx.binary('mul', view.cols(12, 2), _mask(cx, front, camera.cols(0, 2)))
    delta = emit_div(cx, numerator, _math._join(cx, divisor, divisor),
                     seed=lambda context, value: context.binary('recip_exact', value), steps=0)
    pixels = _math._join(cx, cx.binary('add', view.cols(14), delta.cols(0)),
                         cx.binary('sub', view.cols(15), delta.cols(1)))
    projected = cx.binary('mul', front, _finite(cx, pixels))
    xy = _mask(cx, projected, pixels)
    valid = _all(cx, projected, cx.binary('greater', depth, view.cols(16)),
                 cx.binary('lt', cx.binary('greater', depth, view.cols(17)), 1.),
                 cx.binary('ge', xy.cols(0), 0.), cx.binary('lt', xy.cols(0), scene.width),
                 cx.binary('ge', xy.cols(1), 0.), cx.binary('lt', xy.cols(1), scene.height))
    if scene.raster:
        sample = _sample(cx, scene, cam, xy, valid)
        occluded = _all(cx, valid, _finite(cx, sample), cx.binary('lt', cx.binary('neg', sample), 0.),
                        cx.binary('greater', depth, sample))
    else:
        occluded = cx.binary('fill', valid, 0.)
    return world, camera, xy, depth, valid, occluded


def build(m: Scene, G=1):
    if G != 1:
        raise ValueError('one environment per partition required')
    stride = m.cameras * m.width * m.height or 1
    if m.raster and stride > 2**24:
        raise _conv.CapacityError('raster offsets exceed exact float32 index range')
    cx = _conv.Context(G)
    inputs = (cx.temp(max(m.bodies, 1), 12), cx.temp(max(m.cameras, 1), 18),
              cx.temp(m.markers, 1), cx.temp(m.markers, 1), cx.temp(m.markers, 3))
    outputs = tuple(tile.slot for tile in emit(cx, m, *inputs))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args, raster):
        slots = [nl.ndarray(shapes[idx], dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate(args):
            nisa.dma_copy(dst=slots[idx], src=source)
        for op, dest, left, right in ops:
            if op == 'gather':
                nisa.nc_n_gather(dst=slots[dest[0]], data=slots[left[0]], indices=slots[right[0]])
            elif op == 'sample':
                index = slots[left[0]]
                base = slots[right[0]]
                nisa.iota(dst=base, pattern=[[0, m.markers]], channel_multiplier=stride)
                nisa.tensor_tensor(dst=index, data1=base, data2=index, op=nl.add, engine=nisa.engine.gpsimd)
                for marker in range(m.markers):
                    ids = index[:, 0, marker, :]
                    src = raster.ap([[1, 128], [1, 1]], vector_offset=ids, indirect_dim=0)
                    nisa.dma_copy(dst=slots[dest[0]][:, 0, marker, :], src=src)
            else:
                _conv.execute_ops(slots, ((op, dest, left, right),))
        arrays = []
        for idx, slot in enumerate(outputs):
            output = nl.ndarray(shapes[slot], nl.int32 if idx >= 4 else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            arrays.append(output)
        return tuple(arrays)

    @nki.jit
    def project(bodies, views, bodyid, camid, points):
        return launch((bodies, views, bodyid, camid, points), None)

    @nki.jit
    def observe(bodies, views, bodyid, camid, points, raster):
        return launch((bodies, views, bodyid, camid, points), raster)

    physical = shapes[:len(inputs)] + (((128 * stride, 1),) if m.raster else ())
    return _conv.Kernel(BINDING.segment, BINDING.reads[:len(physical)], BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, observe if m.raster else project, physical)


def run(*args, **kwargs):
    scene, data = bind(*args, **kwargs)
    if not scene.markers or not data.nenv:
        return MarkerCameraView(*(getattr(data, name) for name in BINDING.writes))
    fields = ('bodyid', 'camid', 'local_points', *BINDING.writes)
    kernels = {}
    for start in range(0, scene.markers, 128):
        count = min(128, scene.markers - start)
        if count not in kernels:
            kernels[count] = build(replace(scene, markers=count))
        block = data.replace(**{name: getattr(data, name)[:, start:start + count] for name in fields})
        result = kernels[count].simulate(block)
        for name in BINDING.writes:
            getattr(block, name)[:] = getattr(result, name)
    return MarkerCameraView(*(getattr(data, name) for name in BINDING.writes))
