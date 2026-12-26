"""Dynamic Brown-Conrady sampling coordinates and ideal camera rays."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.render.core.camera_distortion import kernel as camera_distortion
from neuron_sim.primitives import prim_recip, prim_rsqrt
from neuron_sim.types import Binding, make_data_class


class LensMap(NamedTuple):
    sample_xy: np.ndarray
    ray: np.ndarray
    valid: np.ndarray


BINDING = Binding('render_lens_distortion', ('intrinsics', 'coefficients', 'enabled'), LensMap._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)
_TOL = 2.**-19


@dataclass(frozen=True)
class LensSpec:
    cameras: int
    height: int
    width: int
    inverse: bool = True
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(intrinsics, coefficients, width, height, enabled=True, *, inverse=True):
    calibration = np.asarray(intrinsics)
    if calibration.ndim != 3 or calibration.shape[-1] != 4 or calibration.dtype != np.float32:
        raise ValueError('expected float32 (E,C,4) intrinsics')
    if any(not isinstance(size, (int, np.integer)) or size <= 0 for size in (width, height)):
        raise ValueError('expected positive integer image dimensions')
    views = calibration.shape[:2]
    distortion = np.asarray(coefficients, np.float32)
    if distortion.shape[-1:] != (5,):
        raise ValueError('expected (k1,k2,p1,p2,k3) coefficients')
    spec = LensSpec(views[1], int(height), int(width), bool(inverse))
    shape = (*views, spec.height, spec.width)
    data = _Data(views[0], np.float32, calibration, np.broadcast_to(distortion, (*views, 5)),
                 np.broadcast_to(np.asarray(enabled, bool), views), np.empty((*shape, 2), np.float32),
                 np.empty((*shape, 3), np.float32), np.empty(shape, bool))
    return spec, data


class _Pixels(camera_distortion._Pixels):
    def tile(self, dtype=nl.float32):
        return self.keep(self.cx.temp(*self.cx.fields['valid'].shape, dtype))

    def require(self, valid, mask):
        self.cx.issue('mul', valid, valid, mask)


def _project(work, right, up, params, valid):
    add, mul, op = work.add, work.mul, work.op
    k1, k2, p1, p2, k3 = params
    radius = add(mul(right, right), mul(up, up))
    radial = op('offset', mul(radius, add(k1, mul(radius, add(k2, mul(radius, k3))))), 1.)
    slope = op('scale', add(k1, mul(radius, add(op('scale', k2, 2.), mul(op('scale', k3, 3.), radius)))), 2.)
    scale = add(radial, op('scale', add(mul(p1, up), mul(p2, right)), 2.))
    horizontal = add(mul(right, scale), mul(p2, radius))
    vertical = add(mul(up, scale), mul(p1, radius))
    slope_x = mul(slope, right)
    jxx = add(add(scale, mul(slope_x, right)), mul(op('scale', p2, 4.), right))
    jyy = add(add(scale, mul(mul(slope, up), up)), mul(op('scale', p1, 4.), up))
    jxy = add(mul(slope_x, up), op('scale', add(mul(p1, right), mul(p2, up)), 2.))
    det = work.sub(mul(jxx, jyy), mul(jxy, jxy))
    work.require(valid, work.finite(det))
    work.require(valid, op('greater', jxx, op('fill', jxx, 0.)))
    work.require(valid, op('greater', det, op('fill', det, _TOL)))
    for diagonal in (jxx, jyy):
        work.require(valid, op('greater', det, op('scale', mul(diagonal, diagonal), _TOL)))
    work.finish(horizontal, vertical, jxx, jxy, jyy, det)
    return horizontal, vertical, jxx, jxy, jyy, det


def _map(cx, targets, params, valid, inverse):
    right, up = targets
    for step in range(11 if inverse else 1):
        work = _Pixels(cx)
        horizontal, vertical, jxx, jxy, jyy, det = _project(work, right, up, params, valid)
        work.temps.extend((horizontal, vertical, jxx, jxy, jyy, det))
        if not inverse:
            work.finish(horizontal, vertical)
            return horizontal, vertical
        sub, mul, op = work.sub, work.mul, work.op
        error_x, error_y = sub(horizontal, targets[0]), sub(vertical, targets[1])
        if step == 10:
            for error, target in zip((error_x, error_y), targets, strict=True):
                limit = op('scale', op('offset', op('abs', target), 1.), _TOL)
                work.require(valid, work.finite(error))
                work.require(valid, work.inside(error, limit))
            work.finish()
            return right, up
        reciprocal = work.recip(work.select(valid, det, 1.))
        delta_x = mul(sub(mul(jyy, error_x), mul(jxy, error_y)), reciprocal)
        delta_y = mul(sub(mul(jxx, error_y), mul(jxy, error_x)), reciprocal)
        next_x = work.select(valid, sub(right, delta_x), 0.)
        next_y = work.select(valid, sub(up, delta_y), 0.)
        work.finish(next_x, next_y)
        if step:
            cx.release(right)
            cx.release(up)
        right, up = next_x, next_y


def emit(cx, model):
    work = _Pixels(cx)
    fields, op, mul = cx.fields, work.op, work.mul
    column, row = work.tile(), work.tile()
    for axis, pixel in enumerate((column, row)):
        cx.ops.append(('grid', pixel.ref(), pixel.ref(), (axis, model.height, 1 - axis, model.width)))
        cx.instructions['GpSimd'] += 1
        cx.issue('offset', pixel, pixel, .5)
    valid = work.custom('expand', work.tile(), fields['enabled'])
    params = [work.custom('expand', work.tile(), fields[name].cols(index))
              for name, size in (('intrinsics', 4), ('coefficients', 5)) for index in range(size)]
    for param in params:
        work.require(valid, work.finite(param))
    zero = op('fill', valid, 0.)
    for focal in params[:2]:
        work.require(valid, op('greater', focal, zero))
    fx, fy, center_x, center_y, *coeff = [work.select(valid, param, float(index < 4))
                                        for index, param in enumerate(params)]
    identity = op('fill', valid, 1.)
    for value in coeff:
        work.require(identity, op('le', op('abs', value), 0.))
    targets = (work.keep(prim_recip.emit_div(cx, work.sub(column, center_x), fx)),
               work.keep(prim_recip.emit_div(cx, work.sub(center_y, row), fy)))
    retained = (column, row, valid, identity, fx, fy, center_x, center_y, *coeff, *targets)
    work.finish(*retained)
    mapped = _map(cx, targets, coeff, valid, model.inverse)
    sample_x = work.select(identity, column, work.add(center_x, mul(fx, mapped[0])))
    sample_y = work.select(identity, row, work.sub(center_y, mul(fy, mapped[1])))
    for sample, size in ((sample_x, model.width), (sample_y, model.height)):
        work.require(valid, op('ge', sample, 0.))
        work.require(valid, op('lt', sample, float(size)))
    right, up = mapped if model.inverse else targets
    length2 = op('offset', work.add(mul(right, right), mul(up, up)), 1.)
    work.require(valid, work.finite(length2))
    factor = work.keep(prim_rsqrt.emit_rsqrt(cx, work.select(valid, length2, 1.)))
    ray = (mul(right, factor), mul(up, factor), op('neg', factor))
    for name, values in (('sample_xy', (sample_x, sample_y)), ('ray', ray)):
        for channel, value in enumerate(values):
            work.custom('write', fields[name], work.select(valid, value, 0.), channel)
    cx.issue('copy', fields['valid'], valid)
    work.finish()
    for tile in (*retained, *mapped):
        cx.release(tile)


def _build(model, group):
    cx = _conv.Context(group)
    pixels = model.height * model.width
    widths = (4, 5, 1, 2 * pixels, 3 * pixels, pixels)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        cx.fields[name] = cx.temp(model.cameras, width, nl.int32 if name in ('enabled', 'valid') else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 6

    @nki.jit
    def kernel(intrinsics, coefficients, enabled):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, value in enumerate((intrinsics, coefficients, enabled)):
            nisa.dma_copy(dst=slots[index], src=value)
        camera_distortion._execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(3, 6)]
        for index in range(3):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 3])
        return outputs[0], outputs[1], outputs[2]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:3], (np.float32, np.float32, np.int32))


def build(m: LensSpec, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def render_lens_distortion(intrinsics, coefficients, width, height, enabled=True, *, inverse=True) -> LensMap:
    spec, data = bind(intrinsics, coefficients, width, height, enabled, inverse=inverse)
    result, _ = _conv.run_segment(spec, data, BINDING.segment)
    return LensMap(result.sample_xy, result.ray, result.valid)
