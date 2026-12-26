"""Resident float32 depth unprojection and stable per-camera prefix packing."""

from collections import namedtuple
from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('depth_point_view', ('depth', 'selected', 'ray_distance', 'camera', 'reference', 'lens', 'limits'),
                  ('points', 'source_pixel', 'count', 'overflow', 'invalid'))
DepthPointView = namedtuple('DepthPointView', BINDING.writes)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Scene:
    cameras: int
    height: int
    width: int
    capacity: int
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(depth, cam_xpos, cam_xmat, intrinsics, capacity, *, ray_distance=False, selected=True,
         depth_min=0, depth_max=np.inf, ref_xpos=None, ref_xmat=None):
    if depth.ndim != 4 or depth.dtype != np.float32:
        raise ValueError('expected float32 depth (E,C,H,W)')
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')
    env, cameras, height, width = depth.shape
    frames = (env, cameras)
    if cam_xpos.shape != (*frames, 3) or cam_xmat.shape != (*frames, 3, 3):
        raise ValueError('expected per-camera poses')
    if cam_xpos.dtype != np.float32 or cam_xmat.dtype != np.float32:
        raise TypeError('expected float32 camera poses')
    if np.asarray(selected).dtype != bool or np.asarray(ray_distance).dtype != bool:
        raise TypeError('expected boolean masks')
    if np.shape(intrinsics)[-1:] != (4,):
        raise ValueError('expected fx, fy, cx, cy')
    camera = np.concatenate((cam_xpos, cam_xmat.reshape(*frames, 9)), axis=-1)
    origin = np.broadcast_to(np.asarray(0 if ref_xpos is None else ref_xpos, np.float32), (env, 3))
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    basis = np.broadcast_to(np.asarray(identity if ref_xmat is None else ref_xmat, np.float32), (env, 3, 3))
    reference = np.concatenate((origin, basis.reshape(env, 9)), axis=-1)
    lens = np.broadcast_to(np.asarray(intrinsics, np.float32), (*frames, 4))
    limits = np.stack([np.broadcast_to(np.asarray(bound, np.float32), frames) for bound in (depth_min, depth_max)], -1)
    pool = (*frames, int(capacity))
    data = _Data(env, np.float32, depth, np.broadcast_to(selected, depth.shape), np.broadcast_to(ray_distance, frames),
                 camera, reference, lens, limits, np.empty((*pool, 3), np.float32), np.empty(pool, np.int32),
                 np.empty(frames, np.int32), np.empty(frames, bool), np.empty(frames, bool))
    return Scene(cameras, height, width, int(capacity)), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, arg = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind == 'grid':
            height, width, axis = arg
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1] * dst.shape[2]], [axis, height], [1 - axis, width]])
        elif kind == 'wide':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'scan':
            ones = _conv._view(slots, arg)
            for group in range(dst.shape[1]):
                for camera in range(dst.shape[2]):
                    nisa.tensor_tensor_scan(dst=dst[:, group, camera, :], data0=ones[:, group, camera, :],
                                            data1=src[:, group, camera, :], initial=0., op0=nl.multiply, op1=nl.add)
        else:
            _conv.execute_ops(slots, (instruction,))


class _Work(_ray_extra._Math):
    def custom(self, kind, src, arg=None, width=None):
        dst = self.keep(self.cx.temp(src.shape[0], width or src.shape[1]))
        self.cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'grid': 'GpSimd'}.get(kind, 'Vector')
        self.cx.instructions[engine] += self.cx.G * src.shape[0] if kind == 'scan' else 1
        return dst

    def wide(self, value):
        return self.custom('wide', value, width=self.cx.fields['depth'].shape[1])

    def every(self, mask):
        result = self.keep(self.cx.temp(mask.shape[0], 1))
        self.cx.issue('min_cols', result, mask)
        return result

    def positive(self, value):
        return self.op('greater', value, self.const(value, 0))

    def le(self, left, right):
        return self.op('lt', self.op('greater', left, right), .5)


def _rigid(cx, pose):
    work = _Work(cx)
    transposed = work.keep(_math.emit_mat_t(cx, pose.cols(3, 9)))
    gram = work.keep(_math.emit_mat_mat(cx, transposed, pose.cols(3, 9)))
    for diagonal in (0, 4, 8):
        cx.issue('offset', gram.cols(diagonal), gram.cols(diagonal), -1.)
    orthogonal = work.every(work.op('le', work.op('abs', gram), 16 * 2.**-23))
    cross = work.keep(_math.emit_cross(cx, transposed.cols(0, 3), transposed.cols(3, 3)))
    determinant = work.keep(_math.emit_dot3(cx, cross, transposed.cols(6, 3)))
    valid = work.all(work.every(work.custom('finite', pose)), orthogonal, work.positive(determinant))
    work.finish(valid)
    return valid


def _frames(cx, cameras):
    work = _Work(cx)
    camera, reference, lens, limits = (cx.fields[name] for name in BINDING.reads[3:])
    lower, upper = limits.cols(0), limits.cols(1)
    ref_valid = work.keep(_rigid(cx, reference))
    valid = work.all(work.keep(_rigid(cx, camera)), work.keep(_conv.gather_static(cx, ref_valid, [0] * cameras)),
                     work.every(work.custom('finite', lens)), work.every(work.positive(lens.cols(0, 2))),
                     work.custom('finite', lower), work.op('ge', lower, 0.), work.op('ge', upper, 0.),
                     work.le(lower, upper))
    ref = work.keep(_conv.gather_static(cx, reference, [0] * cameras))
    inverse = work.keep(_math.emit_mat_t(cx, ref.cols(3, 9)))
    rotation = _math.emit_mat_mat(cx, inverse, camera.cols(3, 9))
    offset = _math.emit_mat_vec(cx, inverse, work.op('sub', camera.cols(0, 3), ref.cols(0, 3)))
    work.finish(valid)
    return valid, rotation, offset


def _local(cx, scene, valid):
    work = _Work(cx)
    depth, lens = cx.fields['depth'], cx.fields['lens']
    axes = []
    for axis in range(2):
        grid = work.custom('grid', depth, (scene.height, scene.width, axis))
        centre = work.op('offset', grid, .5)
        principal = work.wide(lens.cols(axis + 2))
        delta = work.op('sub', principal, centre) if axis else work.op('sub', centre, principal)
        focal = work.wide(work.select(valid, lens.cols(axis), 1.))
        axes.append(work.keep(emit_div(cx, delta, focal)))
    axes.append(work.const(depth, -1))
    scale = work.const(depth, 1)
    for value in axes[:2]:
        magnitude = work.op('abs', value)
        scale = work.select(work.op('greater', magnitude, scale), magnitude, scale)
    inverse = work.recip(scale)
    scaled = [work.op('mul', value, inverse) for value in axes]
    norm = work.keep(emit_rsqrt(cx, work.dot(scaled, scaled)))
    ray = work.wide(cx.fields['ray_distance'])
    local = [work.op('mul', depth, work.select(ray, work.op('mul', unit, norm), raw))
             for unit, raw in zip(scaled, axes, strict=True)]
    work.finish(*local)
    return local


def _samples(cx, scene):
    work = _Work(cx)
    valid, rotation, offset = map(work.keep, _frames(cx, scene.cameras))
    local = tuple(map(work.keep, _local(cx, scene, valid)))
    points = []
    for axis in range(3):
        row = _Work(cx)
        dot = row.dot([row.wide(rotation.cols(3 * axis + col)) for col in range(3)], local)
        points.append(cx.binary('add', dot, row.wide(offset.cols(axis))))
        row.finish()
    depth, selected, limits = (cx.fields[name] for name in ('depth', 'selected', 'limits'))
    measured = work.all(work.custom('finite', depth), work.positive(depth))
    inside = work.all(work.le(work.wide(limits.cols(0)), depth), work.le(depth, work.wide(limits.cols(1))))
    finite = work.all(*(work.custom('finite', value) for value in points))
    good = work.select(selected, work.all(measured, work.select(inside, finite, 1.)), 1.)
    cx.issue('lt', cx.fields['invalid'], work.all(valid, work.every(good)), .5)
    keep = work.all(selected, measured, inside, finite, work.wide(valid))
    work.finish(keep)
    return points, keep


def emit(cx, scene):
    points, keep = _samples(cx, scene)
    work = _Work(cx)
    rank = work.custom('scan', keep, work.const(keep, 1).ref())
    total = rank.cols(rank.shape[1] - 1)
    overflow = cx.fields['overflow']
    cx.issue('ge', overflow, total, float(scene.capacity + 1))
    cx.issue('copy', cx.fields['count'], work.select(overflow, work.const(total, scene.capacity), total))
    if scene.capacity:
        packed, source = cx.fields['points'], cx.fields['source_pixel']
        pixel = work.op('offset', work.custom('grid', keep, (1, keep.shape[1], 0)), 1.)
        cx.issue('fill', packed, packed, 0.)
        cx.issue('fill', source, source, -1.)
        for slot in range(min(scene.capacity, keep.shape[1])):
            step = _Work(cx)
            match = step.all(keep, step.custom('equal', rank, float(slot + 1)))
            for axis, value in enumerate(points):
                cx.issue('sum_cols', packed.cols(3 * slot + axis), step.select(match, value, 0.))
            index = step.keep(cx.temp(scene.cameras, 1))
            cx.issue('sum_cols', index, step.op('mul', match, pixel))
            cx.issue('offset', source.cols(slot), index, -1.)
            step.finish()
    work.finish()
    _math._release(cx, keep, *points)


def build(m: Scene, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(scene, groups):
    cx = _conv.Context(groups)
    pixels, capacity = scene.height * scene.width, scene.capacity
    if not scene.cameras or not pixels:
        raise ValueError('physical tiles require nonempty images')
    widths = (pixels, pixels, 1, 12, 12, 4, 2, 3 * capacity, capacity, 1, 1, 1)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        if width:
            cx.fields[name] = cx.temp(1 if name == 'reference' else scene.cameras, width)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    cx.instructions['DMA'] = len(cx.fields)
    emit(cx, scene)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    first = len(BINDING.reads)

    @nki.jit
    def kernel(depth, selected, ray_distance, camera, reference, lens, limits):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, src in enumerate((depth, selected, ray_distance, camera, reference, lens, limits)):
            nisa.dma_copy(dst=slots[index], src=src)
        _execute(slots, ops)
        result = []
        for index, name in enumerate(outputs):
            dtype = nl.float32 if name == 'points' else nl.int32
            out = nl.ndarray(shapes[first + index], dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[first + index])
            result.append(out)
        return tuple(result)

    types = (np.float32, np.int32, np.int32, np.float32, np.float32, np.float32, np.float32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.peak,
                        kernel, shapes[:first], types, output_names=outputs)


def depth_point_view(*args, **kwargs):
    scene, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(scene, data, BINDING.segment)
    return DepthPointView(*(getattr(result, name) for name in BINDING.writes))
