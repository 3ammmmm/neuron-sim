"""Runtime Brown-Conrady inversion and raster sampling on resident camera tiles."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('camera_distortion', ('rgb', 'depth', 'geomid', 'valid', 'intrinsics', 'coefficients'),
                  ('out_rgb', 'out_depth', 'out_geomid', 'out_valid', 'source_xy'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class CameraSpec:
    cameras: int
    height: int
    width: int
    words: int = 1
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


class DistortedFrame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    geomid: np.ndarray
    valid: np.ndarray
    source_xy: np.ndarray


def bind(rgb, depth, geomid, valid, intrinsics, coefficients):
    shape = valid.shape
    if (len(shape) != 4 or not min(shape[1:]) or depth.shape != shape or geomid.shape != shape
            or rgb.shape != (*shape, 3)):
        raise ValueError('expected matching (E,C,H,W) frames and RGB triples')
    if any(field.dtype != np.float32 for field in (rgb, depth, intrinsics, coefficients)):
        raise TypeError('camera and raster precision must be float32')
    if valid.dtype != np.bool_ or geomid.dtype.kind != 'i':
        raise TypeError('expected signed IDs and boolean validity')

    def cameras(field, size):
        if field.shape not in ((shape[1], size), (*shape[:2], size)):
            raise ValueError('expected parameters per camera or per environment and camera')
        return np.broadcast_to(field, (*shape[:2], size))

    words = 2 if geomid.itemsize == 8 else 1
    ids = np.ascontiguousarray(geomid, dtype=np.int64 if words == 2 else np.int32).view(np.int32)
    data = _Data(shape[0], np.float32, rgb, depth, ids, valid, cameras(intrinsics, 4), cameras(coefficients, 5),
                 np.empty_like(rgb), np.empty_like(depth), np.empty_like(ids), np.empty_like(valid),
                 np.empty((*shape, 2), np.float32))
    return CameraSpec(*shape[1:], words), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, arg = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'grid':
            nisa.iota(dst=dst, pattern=[[0, dst.shape[1] * dst.shape[2]], [arg[0], arg[1]], [arg[2], arg[3]]])
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, dst.shape[3]), engine=nisa.vector_engine)
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'limit':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.minimum, operand0=arg, engine=nisa.vector_engine)
        elif kind == 'read':
            nisa.tensor_copy(dst=dst, src=src[:, :, :, arg::3], engine=nisa.vector_engine)
        elif kind == 'write':
            nisa.tensor_copy(dst=dst[:, :, :, arg::(dst.shape[3] // src.shape[3])], src=src, engine=nisa.vector_engine)
        elif kind == 'word':
            nisa.tensor_scalar(dst=dst, data=src[:, :, :, arg::2], op0=nl.bitwise_or, operand0=0,
                               engine=nisa.vector_engine)
        elif kind == 'pack':
            nisa.tensor_scalar(dst=dst[:, :, :, arg::2], data=src, op0=nl.bitwise_or, operand0=0,
                               engine=nisa.vector_engine)
        elif kind == 'gather':
            indices = _conv._view(slots, arg)
            for group in range(dst.shape[1]):
                for camera in range(dst.shape[2]):
                    nisa.nc_n_gather(dst=dst[:, group, camera, :], data=src[:, group, camera, :],
                                     indices=indices[:, group, camera, :])
        else:
            _conv.execute_ops(slots, (instruction,))


class _Pixels(_ray_prim._Work):
    def custom(self, kind, dst, src, arg=None):
        self.cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        self.cx.instructions[engine] += self.cx.G * dst.shape[0] if kind == 'gather' else 1
        return dst

    def tile(self, dtype=nl.float32):
        return self.keep(self.cx.temp(*self.cx.fields['depth'].shape, dtype))

    def finite(self, value):
        return self.custom('finite', self.tile(), value)

    def add(self, first, second):
        return self.op('add', first, second)

    def sub(self, first, second):
        return self.op('sub', first, second)

    def mul(self, first, second):
        return self.op('mul', first, second)

    def floor(self, value):
        rounded = self.tile(nl.int32)
        self.cx.issue('copy', rounded, value)
        return self.sub(rounded, self.op('greater', rounded, value))


def _inverse(cx, model, centres):
    setup = _Pixels(cx)
    params = [setup.custom('expand', setup.tile(), cx.fields[name].cols(index))
              for name, size in (('intrinsics', 4), ('coefficients', 5)) for index in range(size)]
    focal_x, focal_y, centre_x, centre_y, radial1, radial2, tan1, tan2, radial3 = params
    good = setup.op('fill', focal_x, 1.)
    zero = setup.op('fill', focal_x, 0.)
    eps = 2.**-19
    cutoff = setup.op('fill', focal_x, eps)

    def require(mask):
        cx.issue('mul', good, good, mask)

    for param in params:
        require(setup.finite(param))
    for focal in (focal_x, focal_y):
        require(setup.op('greater', focal, zero))
    for param in params:
        safe = setup.select(good, param, 1. if param in (focal_x, focal_y) else 0.)
        cx.issue('copy', param, safe)
    targets = [setup.keep(prim_recip.emit_div(cx, setup.sub(pixel, centre), focal))
               for pixel, centre, focal in zip(centres, (centre_x, centre_y), (focal_x, focal_y), strict=True)]
    setup.finish(*params, *targets, good, zero, cutoff)
    source_x, source_y = targets
    for step in range(11):
        work = _Pixels(cx)
        add, sub, mul, op = work.add, work.sub, work.mul, work.op
        square_x, square_y = mul(source_x, source_x), mul(source_y, source_y)
        radius = add(square_x, square_y)
        radial = mul(radius, add(radial1, mul(radius, add(radial2, mul(radius, radial3)))))
        slope = op('scale', add(radial1, mul(radius, add(op('scale', radial2, 2.),
                                                       mul(op('scale', radial3, 3.), radius)))), 2.)
        cross = op('scale', add(mul(tan1, source_y), mul(tan2, source_x)), 2.)
        scale = add(op('offset', radial, 1.), cross)
        delta = add(radial, cross)
        err_x = add(add(sub(source_x, targets[0]), mul(source_x, delta)), mul(tan2, radius))
        err_y = add(add(sub(source_y, targets[1]), mul(source_y, delta)), mul(tan1, radius))
        diag_x = add(add(scale, mul(slope, square_x)), mul(op('scale', tan2, 4.), source_x))
        diag_y = add(add(scale, mul(slope, square_y)), mul(op('scale', tan1, 4.), source_y))
        off = add(mul(mul(slope, source_x), source_y), op('scale', add(mul(tan1, source_x), mul(tan2, source_y)), 2.))
        det = sub(mul(diag_x, diag_y), mul(off, off))
        require(op('greater', diag_x, zero))
        require(op('greater', det, cutoff))
        require(work.finite(det))
        if step == 10:
            for error, target in zip((err_x, err_y), targets, strict=True):
                limit = op('scale', op('offset', op('abs', target), 1.), eps)
                require(work.finite(error))
                require(work.inside(error, limit))
            work.finish()
            break
        reciprocal = work.recip(work.select(good, det, 1.))
        next_x = sub(source_x, mul(sub(mul(diag_y, err_x), mul(off, err_y)), reciprocal))
        next_y = sub(source_y, mul(sub(mul(diag_x, err_y), mul(off, err_x)), reciprocal))
        work.finish(next_x, next_y)
        if step:
            cx.release(source_x)
            cx.release(source_y)
        source_x, source_y = next_x, next_y

    pixels = []
    for pixel, focal, value, target, size in zip(centres, (focal_x, focal_y), (source_x, source_y), targets,
                                                 (model.width, model.height), strict=True):
        mapped = setup.add(pixel, setup.mul(focal, setup.sub(value, target)))
        require(setup.op('ge', mapped, .5))
        require(setup.op('le', mapped, size - .5))
        pixels.append(mapped)
    safe_pixels = tuple(setup.select(good, pixel, .5) for pixel in pixels)
    setup.finish(*safe_pixels)
    for tile in (*params, *targets, zero, cutoff, source_x, source_y):
        cx.release(tile)
    return good, safe_pixels


def emit(cx, model):
    fields = cx.fields
    centres = (cx.temp(*fields['depth'].shape), cx.temp(*fields['depth'].shape))
    for axis, centre in enumerate(centres):
        cx.ops.append(('grid', centre.ref(), centre.ref(), (axis, model.height, 1 - axis, model.width)))
        cx.instructions['GpSimd'] += 1
        cx.issue('offset', centre, centre, .5)
    inside, pixels = _inverse(cx, model, centres)
    for centre in centres:
        cx.release(centre)
    work = _Pixels(cx)
    op, mul = work.op, work.mul
    depth, ids = fields['depth'], fields['geomid']
    words = [ids] if model.words == 1 else [work.custom('word', work.tile(nl.int32), ids, index) for index in range(2)]
    present = mul(fields['valid'], op('ge', words[-1], 0.))
    present = mul(present, mul(work.finite(depth), op('greater', depth, op('fill', depth, 0.))))
    colors = [work.custom('read', work.tile(), fields['rgb'], index) for index in range(3)]
    for color in colors:
        present = mul(present, work.finite(color))

    def address(col, row):
        result = work.tile(nl.uint32)
        cx.issue('add', result, op('scale', row, float(model.width)), col)
        return result

    def gather(field, index, dtype=nl.float32):
        return work.custom('gather', work.tile(dtype), field, index.ref())

    nearest = address(*(work.floor(pixel) for pixel in pixels))
    hit = mul(inside, gather(present, nearest))
    cx.issue('copy', fields['out_valid'], hit)
    cx.issue('copy', fields['out_depth'], work.select(hit, gather(depth, nearest), -1.))
    for index, word in enumerate(words):
        result = fields['out_geomid'] if model.words == 1 else work.tile(nl.int32)
        cx.issue('fill', result, result, -1.)
        cx.issue('copy_if', result, gather(word, nearest, nl.int32), hit)
        if model.words == 2:
            work.custom('pack', fields['out_geomid'], result, index)

    def axis(index, size):
        pixel = pixels[index]
        work.custom('write', fields['source_xy'], work.select(hit, pixel, 0.), index)
        shifted = op('offset', pixel, -.5)
        base = work.floor(shifted)
        upper = work.custom('limit', work.tile(), op('offset', base, 1.), float(size - 1))
        fraction = work.sub(shifted, base)
        return (base, upper), (op('offset', op('neg', fraction), 1.), fraction)

    columns, horizontal = axis(0, model.width)
    rows, vertical = axis(1, model.height)
    taps = [address(col, row) for row in rows for col in columns]
    work.finish(*taps, *horizontal, *vertical, hit, present, *colors)
    for channel, color in enumerate(colors):
        clean = work.select(present, color, 0.)
        values = [gather(clean, tap) for tap in taps]
        lines = [work.add(mul(values[start], horizontal[0]), mul(values[start + 1], horizontal[1])) for start in (0, 2)]
        filtered = work.add(mul(lines[0], vertical[0]), mul(lines[1], vertical[1]))
        work.custom('write', fields['out_rgb'], work.select(hit, filtered, 0.), channel)
        work.finish()
    for tile in (*taps, *horizontal, *vertical, hit, present, *colors, inside, *pixels):
        cx.release(tile)


def build(m: CameraSpec, G=1):
    cx = _conv.Context(G)
    count = m.height * m.width
    widths = (3 * count, count, m.words * count, count, 4, 5, 3 * count, count, m.words * count, count, 2 * count)
    for index, name in enumerate(BINDING.reads + BINDING.writes):
        cx.fields[name] = cx.temp(m.cameras, widths[index], nl.int32 if index in (2, 3, 8, 9) else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 11

    @nki.jit
    def kernel(rgb, depth, geomid, valid, intrinsics, coefficients):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (rgb, depth, geomid, valid, intrinsics, coefficients)
        for index in range(6):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(6, 11)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 6])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:6], (np.float32, np.float32, np.int32, np.int32, np.float32, np.float32))


def camera_distortion(rgb, depth, geomid, valid, intrinsics, coefficients):
    """Warp float32 frames, preserving nearest signed IDs including two-word int64 IDs."""
    spec, data = bind(rgb, depth, geomid, valid, intrinsics, coefficients)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    ids = result.out_geomid.view(np.int64) if spec.words == 2 else result.out_geomid.astype(geomid.dtype, copy=False)
    return DistortedFrame(result.out_rgb, result.out_depth, ids, result.out_valid, result.source_xy)
