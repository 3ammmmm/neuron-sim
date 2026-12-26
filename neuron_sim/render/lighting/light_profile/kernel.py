"""Runtime angular light profiles on resident receiver/light tiles."""

from dataclasses import dataclass, field
from math import pi, prod, tau
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('light_profile', ('pnt', 'normal', 'valid', 'light_xpos', 'light_xmat', 'profile', 'light_valid'),
                  ('intensity', 'per_light', 'irradiance'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class ProfileShading(NamedTuple):
    intensity: np.ndarray
    per_light: np.ndarray
    irradiance: np.ndarray


@dataclass(frozen=True)
class ProfileSpec:
    receivers: int
    lights: int
    height: int
    width: int
    _kernels: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(pnt, normal, valid, *, light_xpos, light_xmat, profile, light_valid=True):
    shape = valid.shape
    if not shape or pnt.shape != (*shape, 3) or normal.shape != pnt.shape:
        raise ValueError('expected points and normals per receiver')
    if profile.ndim != 3 or not all(profile.shape[1:]):
        raise ValueError('expected profile (L,H,W) with nonempty angular axes')
    lights = (shape[0], profile.shape[0])
    if light_xpos.shape != (*lights, 3) or light_xmat.shape != (*lights, 3, 3):
        raise ValueError('expected a position and rotation per light')
    if any(value.dtype != np.float32 for value in (pnt, normal, light_xpos, light_xmat, profile)):
        raise TypeError('expected float32 inputs')
    if valid.dtype != np.bool_ or np.asarray(light_valid).dtype != np.bool_:
        raise TypeError('expected boolean masks')
    table = np.broadcast_to(profile, (shape[0], *profile.shape))
    pairs = (*shape, lights[1])
    data = _Data(shape[0], np.float32, pnt, normal, valid, light_xpos, light_xmat, table,
                 np.broadcast_to(light_valid, lights), np.empty(pairs, np.float32), np.empty(pairs, np.float32),
                 np.empty(shape, np.float32))
    return ProfileSpec(prod(shape[1:]), *profile.shape), data


def _custom(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'lookup' else 1


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'repeat':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            texture_sample._execute(slots, (instruction,))


def _clean(cx, src, mask):
    finite = cx.temp(*src.shape)
    _custom(cx, 'finite', finite, src)
    good = cx.temp(src.shape[0], 1)
    cx.issue('min_cols', good, finite)
    cx.issue('mul', mask, mask, good)
    clean = cx.select(finite, src, 0.)
    _math._release(cx, finite, good)
    return clean


def _unit(cx, vector, mask=None):
    squared = _math.emit_dot3(cx, vector, vector)
    zero = cx.binary('le', squared, 0.)
    one = cx.binary('fill', squared, 1.)
    cx.issue('copy_if', squared, one, zero)
    if mask is not None:
        cx.issue('fill', one, one, 0.)
        cx.issue('copy_if', mask, one, zero)
    _math._release(cx, zero, one)
    inverse = emit_rsqrt(cx, squared)
    unit = _math._scale(cx, inverse, vector)
    cx.release(inverse)
    return unit, squared


def _split(cx, position):
    rounded = cx.temp(*position.shape, nl.int32)
    cx.issue('copy', rounded, position)
    lower = cx.binary('greater', rounded, position)
    cx.issue('sub', lower, rounded, lower)
    cx.release(rounded)
    cx.issue('sub', position, position, lower)
    return lower


def _wrap(cx, column, width):
    negative = cx.binary('lt', column, 0.)
    shift = cx.binary('scale', negative, float(width))
    cx.issue('add', column, column, shift)
    _math._release(cx, negative, shift)


def _blend(cx, first, second, fraction):
    complement = cx.binary('scale', fraction, -1.)
    cx.issue('offset', complement, complement, 1.)
    cx.issue('mul', first, first, complement)
    cx.issue('mul', second, second, fraction)
    cx.issue('add', first, first, second)
    _math._release(cx, complement, second)
    return first


def _sample(cx, spec, local, table):
    axis_x, axis_y, axis_z = (local.cols(index) for index in range(3))
    squared = cx.binary('mul', axis_x, axis_x)
    term = cx.binary('mul', axis_y, axis_y)
    cx.issue('add', squared, squared, term)
    cx.release(term)
    pole = cx.binary('le', squared, 2.**-46)
    constant = cx.binary('fill', squared, 1.)
    cx.issue('copy_if', squared, constant, pole)
    radius = emit_rsqrt(cx, squared)
    cx.issue('mul', radius, radius, squared)
    cx.release(squared)
    cx.issue('fill', constant, constant, 0.)
    cx.issue('copy_if', radius, constant, pole)
    column = emit_atan2(cx, axis_y, axis_x)
    cx.issue('copy_if', column, constant, pole)
    _math._release(cx, constant, pole)
    row = emit_atan2(cx, radius, axis_z)
    cx.release(radius)
    cx.issue('scale', column, column, 1 / tau)
    cx.issue('scale', column, column, float(spec.width))
    cx.issue('scale', row, row, 1 / pi)
    cx.issue('scale', row, row, float(spec.height - 1))
    _custom(cx, 'clamp', row, row, float(spec.height - 1))
    left, top = _split(cx, column), _split(cx, row)
    _wrap(cx, left, spec.width)
    right = cx.binary('offset', left, 1.)
    edge = cx.binary('ge', right, float(spec.width))
    cx.issue('scale', edge, edge, float(spec.width))
    cx.issue('sub', right, right, edge)
    cx.release(edge)
    bottom = cx.binary('offset', top, 1.)
    _custom(cx, 'clamp', bottom, bottom, float(spec.height - 1))

    def scanline(line):
        cx.issue('scale', line, line, float(spec.width))
        values = []
        for col in (left, right):
            indices = cx.temp(*line.shape, nl.uint32)
            cx.issue('add', indices, line, col)
            value = cx.temp(*line.shape)
            for lamp in range(spec.lights):
                span = (lamp * spec.receivers, spec.receivers)
                _custom(cx, 'lookup', value.rows(*span), table.rows(lamp, 1), indices.rows(*span).ref())
            cx.release(indices)
            values.append(value)
        cx.release(line)
        return _blend(cx, *values, column)

    result = _blend(cx, scanline(top), scanline(bottom), row)
    _math._release(cx, left, right, column, row)
    return result


def emit(cx, spec):
    fields = cx.fields
    count = spec.receivers
    hit = cx.binary('copy', fields['valid'])
    active = cx.binary('copy', fields['light_valid'])
    points = _clean(cx, fields['pnt'], hit)
    normals = _clean(cx, fields['normal'], hit)
    source = _clean(cx, fields['light_xpos'], active)
    matrix = _clean(cx, fields['light_xmat'], active)
    table = _clean(cx, fields['profile'], active)
    cross = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    determinant = _math.emit_dot3(cx, matrix.cols(0, 3), cross)
    bad = cx.binary('le', determinant, 0.)
    cx.issue('fill', determinant, determinant, 0.)
    cx.issue('copy_if', active, determinant, bad)
    _math._release(cx, cross, determinant, bad)
    normal, length = _unit(cx, normals)
    _math._release(cx, normals, length)

    def expand(tile):
        result = cx.temp(count * spec.lights, tile.shape[1])
        for lamp in range(spec.lights):
            _custom(cx, 'repeat', result.rows(lamp * count, count), tile.rows(lamp, 1))
        cx.release(tile)
        return result

    delta, enabled = expand(source), expand(active)
    for lamp in range(spec.lights):
        span = (lamp * count, count)
        cx.issue('sub', delta.rows(*span), points, delta.rows(*span))
        cx.issue('mul', enabled.rows(*span), hit, enabled.rows(*span))
    _math._release(cx, points, hit)
    ray, squared = _unit(cx, delta, enabled)
    cx.release(delta)
    rotation = expand(matrix)
    local = _math.emit_mat_t_vec(cx, rotation, ray)
    cx.release(rotation)
    sample = _sample(cx, spec, local, table)
    _math._release(cx, local, table)
    intensity = cx.select(enabled, sample, 0.)
    _math._release(cx, enabled, sample)
    attenuation = emit_recip(cx, squared)
    cx.release(squared)
    for lamp in range(spec.lights):
        span = (lamp * count, count)
        cosine = _math.emit_dot3(cx, ray.rows(*span), normal)
        cx.issue('scale', cosine, cosine, -1.)
        _custom(cx, 'clamp', cosine, cosine, 1.)
        cx.issue('copy', fields['intensity'].cols(lamp), intensity.rows(*span))
        cx.issue('mul', cosine, cosine, intensity.rows(*span))
        cx.issue('mul', fields['per_light'].cols(lamp), cosine, attenuation.rows(*span))
        cx.release(cosine)
    cx.issue('sum_cols', fields['irradiance'], fields['per_light'])
    _math._release(cx, ray, normal, intensity, attenuation)


def _empty_sum(cx, count):
    tile = cx.temp(count, 1)
    cx.issue('fill', tile, tile, 0.)
    cx.instructions['DMA'] = 1
    shape, ops = cx.shapes[0], tuple(cx.ops)

    @nki.jit
    def kernel(valid):
        zero = nl.ndarray(valid.shape, nl.float32, buffer=nl.sbuf)
        _conv.execute_ops((zero,), ops)
        output = nl.ndarray(valid.shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=zero)
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, cx.G, cx.instructions, cx.peak,
                        kernel, (shape,), (np.int32,), input_names=('valid',), output_names=('irradiance',))


def build(m: ProfileSpec, G=1):
    cx = _conv.Context(G)
    count, lights = m.receivers, m.lights
    if not count:
        raise ValueError('physical tiles require receivers')
    if not lights:
        return _empty_sum(cx, count)
    layout = ((count, 3), (count, 3), (count, 1), (lights, 3), (lights, 9), (lights, m.height * m.width),
              (lights, 1), (count, lights), (count, lights), (count, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'light_valid') else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout)

    @nki.jit
    def kernel(pnt, normal, valid, light_xpos, light_xmat, profile, light_valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, normal, valid, light_xpos, light_xmat, profile, light_valid)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in range(7, 10)]
        for index in range(3):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 7])
        return outputs[0], outputs[1], outputs[2]

    types = tuple(np.int32 if name in ('valid', 'light_valid') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:7], types)


def shade(pnt, normal, valid, *, light_xpos, light_xmat, profile, light_valid=True):
    spec, data = bind(pnt, normal, valid, light_xpos=light_xpos, light_xmat=light_xmat,
                      profile=profile, light_valid=light_valid)
    if spec.receivers:
        data, _ = _conv.run_segment(spec, data, BINDING.segment)
    return ProfileShading(data.intensity, data.per_light, data.irradiance)
