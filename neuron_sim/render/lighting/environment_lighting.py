"""Runtime latitude-longitude environment lighting for float32 pixel batches."""

from dataclasses import dataclass, field
from math import pi, prod, tau

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.texture.texture_mip_sample import kernel as texture_mip_sample
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="environment_lighting",
    summary="Runtime latitude-longitude environment lighting for float32 pixel batches.",
    reference=(),
    kernel=("build", "BINDING", "EnvironmentSpec", "bind", "emit", "environment_light"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
    pattern="prepared",
    prepare="bind",
)

BINDING = Binding('environment_lighting',
                  ('normal', 'view', 'valid', 'base_rgb', 'mat_specular', 'roughness', 'env_xmat', 'levels'),
                  ('diffuse', 'specular', 'rgb', 'hit'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class EnvironmentSpec:
    samples: int
    layout: tuple
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels):
    shape = valid.shape
    if not shape or any(value.shape != (*shape, 3) for value in (normal, view, base_rgb)):
        raise ValueError('expected (E,...) mask and (E,...,3) vectors')
    nenv = shape[0]
    if mat_specular.shape != shape or roughness.shape != shape or env_xmat.shape not in ((3, 3), (nenv, 3, 3)):
        raise ValueError('expected per-pixel material and shared or per-environment rotation')
    fields = normal, view, base_rgb, mat_specular, roughness, env_xmat
    if valid.dtype != np.bool_ or any(value.dtype != np.float32 for value in fields):
        raise TypeError('expected boolean mask and float32 fields')
    if not len(levels) or any(level.ndim != 3 or level.shape[2] != 3 or not level.size for level in levels):
        raise ValueError('expected nonempty RGB mip levels')
    if any(level.dtype.kind != 'f' and level.dtype != np.uint8 for level in levels):
        raise TypeError('expected float or uint8 RGB')
    layout = tuple((*level.shape[:2], level.dtype == np.uint8) for level in levels)
    packed = np.concatenate([level.reshape(-1) for level in levels], dtype=np.float32)
    data = _Data(nenv, np.float32, normal, view, valid, base_rgb, mat_specular, roughness,
                 np.broadcast_to(env_xmat, (nenv, 3, 3)), np.broadcast_to(packed, (nenv, packed.size)),
                 np.empty_like(normal), np.empty_like(normal), np.empty_like(normal), np.empty_like(valid))
    return EnvironmentSpec(prod(shape[1:]), layout), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'maximum':
            nisa.tensor_reduce(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.max, axis=(3,))
        elif kind == 'expand':
            nisa.tensor_copy(dst=_conv._view(slots, dest), src=_conv._view(slots, left).broadcast(2, right),
                             engine=nisa.vector_engine)
        else:
            texture_mip_sample._execute(slots, (instruction,))


def _issue(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    engine = {'lookup': 'GpSimd', 'finite': 'Scalar'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'lookup' else 1


def _direction(cx, vector, hit):
    """Keep the largest component in [1,2) without rounding the direction."""
    magnitude = cx.binary('abs', vector)
    maximum = cx.temp(vector.shape[0], 1)
    _issue(cx, 'maximum', maximum, magnitude)
    cx.release(magnitude)
    nonzero = cx.binary('ge', maximum, 2.**-149)
    cx.issue('mul', hit, hit, nonzero)
    cx.release(nonzero)
    scale = cx.binary('fill', maximum, 1.)
    for op, threshold, multiplier in (('lt', 2.**-48, 2.**100), ('ge', 2.**48, 2.**-96)):
        mask = cx.binary(op, maximum, threshold)
        factor = cx.binary('fill', maximum, multiplier)
        cx.issue('copy_if', scale, factor, mask)
        _math._release(cx, mask, factor)
    safe = cx.select(hit, maximum, 1.)
    cx.release(maximum)
    cx.issue('mul', safe, safe, scale)
    cx.issue('mask_bits', safe, safe, 0x7f800000)
    inverse = emit_recip(cx, safe, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
    cx.release(safe)
    scaled = cx.temp(*vector.shape)
    cx.issue('fill', scaled, scaled, 0.)
    for channel in range(3):
        cx.issue('copy_if', scaled.cols(channel), vector.cols(channel), hit)
    _issue(cx, 'weight', scaled, scaled, scale)
    _issue(cx, 'weight', scaled, scaled, inverse)
    _math._release(cx, scale, inverse)
    return scaled


def _uv(cx, direction, rotation, hit):
    local = _math.emit_mat_t_vec(cx, rotation, direction)
    east, north, up = (local.cols(index) for index in range(3))
    horizontal = cx.binary('mul', local.cols(0, 2), local.cols(0, 2))
    square = cx.binary('add', horizontal.cols(0), horizontal.cols(1))
    cx.release(horizontal)
    nonzero = cx.binary('ge', square, 2.**-149)
    safe = cx.select(nonzero, square, 1.)
    inverse = emit_rsqrt(cx, safe)
    radius = cx.binary('mul', square, inverse)
    _math._release(cx, nonzero, safe, inverse, square)
    magnitude = cx.binary('abs', local.cols(0, 2))
    extent = cx.temp(*radius.shape)
    _issue(cx, 'maximum', extent, magnitude)
    positive = cx.binary('ge', extent, 2.**-149)
    _math._release(cx, magnitude, extent)
    longitude = emit_atan2(cx, north, east)
    latitude = emit_atan2(cx, radius, up)
    _math._release(cx, local, radius)
    cx.issue('mul', positive, positive, hit)
    across = cx.select(positive, longitude, 0.)
    down = cx.select(hit, latitude, 0.)
    _math._release(cx, positive, longitude, latitude)
    cx.issue('scale', across, across, 1 / tau)
    cx.issue('offset', across, across, .5)
    cx.issue('scale', down, down, 1 / pi)
    return across, down


def _axis(cx, coord, size, wrap):
    fraction = cx.binary('scale', coord, float(size))
    cx.issue('offset', fraction, fraction, -.5)
    if not wrap:
        _issue(cx, 'clamp', fraction, fraction, float(size - 1))
    rounded = cx.temp(*coord.shape, nl.int32)
    cx.issue('copy', rounded, fraction)
    lower = cx.binary('greater', rounded, fraction)
    cx.issue('sub', lower, rounded, lower)
    cx.release(rounded)
    cx.issue('sub', fraction, fraction, lower)
    upper = cx.binary('offset', lower, 1.)
    if wrap:
        for value, op, limit, shift in ((lower, 'lt', 0., size), (upper, 'ge', float(size), -size)):
            mask = cx.binary(op, value, limit)
            cx.issue('scale', mask, mask, float(shift))
            cx.issue('add', value, value, mask)
            cx.release(mask)
    else:
        _issue(cx, 'clamp', upper, upper, float(size - 1))
    return lower, upper, fraction


def _sample(cx, uv, level, offset):
    height, width, byte = level
    left, right, across = _axis(cx, uv[0], width, True)
    top, bottom, down = _axis(cx, uv[1], height, False)

    def fetch(row, col):
        address = cx.binary('add', row, col)
        cx.issue('scale', address, address, 3.)
        indices = cx.temp(address.shape[0], 3, nl.uint32)
        for channel in range(3):
            cx.issue('offset', indices.cols(channel), address, float(offset + channel))
        cx.release(address)
        color = cx.temp(*indices.shape)
        _issue(cx, 'lookup', color, cx.fields['levels'], indices)
        cx.release(indices)
        return color

    def blend(first, second, fraction):
        complement = cx.binary('neg', fraction)
        cx.issue('offset', complement, complement, 1.)
        _issue(cx, 'weight', first, first, complement)
        _issue(cx, 'weight', second, second, fraction)
        cx.issue('add', first, first, second)
        _math._release(cx, second, complement)
        return first

    def horizontal(row):
        cx.issue('scale', row, row, float(width))
        return blend(fetch(row, left), fetch(row, right), across)

    color = blend(horizontal(top), horizontal(bottom), down)
    _math._release(cx, left, right, across, top, bottom, down)
    if byte:
        cx.issue('scale', color, color, 1 / 255)
    return color


def emit(cx, model):
    fields = cx.fields
    count = model.samples
    rotation = cx.temp(count, 9)
    _issue(cx, 'expand', rotation, fields['env_xmat'], count)
    hit = cx.binary('copy', fields['valid'])
    for value in (fields['normal'], fields['view'], fields['base_rgb'], fields['mat_specular'],
                  fields['roughness'], rotation):
        finite = cx.temp(*value.shape)
        _issue(cx, 'finite', finite, value)
        mask = cx.temp(count, 1)
        cx.issue('min_cols', mask, finite)
        cx.issue('mul', hit, hit, mask)
        _math._release(cx, finite, mask)
    surface = _direction(cx, fields['normal'], hit)
    eye = _direction(cx, fields['view'], hit)
    cx.issue('copy', fields['hit'], hit)
    factor = _math.emit_dot3(cx, surface, eye)
    cx.issue('scale', factor, factor, 2.)
    reflected = cx.temp(count, 3)
    _issue(cx, 'weight', reflected, surface, factor)
    norm_squared = _math.emit_dot3(cx, surface, surface)
    _issue(cx, 'weight', eye, eye, norm_squared)
    cx.release(norm_squared)
    cx.issue('sub', reflected, reflected, eye)
    _math._release(cx, factor, eye)
    direct = _uv(cx, surface, rotation, hit)
    mirror = _uv(cx, reflected, rotation, hit)
    _math._release(cx, surface, reflected, rotation)
    diffuse = _sample(cx, direct, model.layout[0], 0)
    _math._release(cx, *direct)
    lod = cx.temp(count, 1)
    _issue(cx, 'clamp', lod, fields['roughness'], 1.)
    cx.issue('scale', lod, lod, float(len(model.layout) - 1))
    specular = cx.temp(count, 3)
    cx.issue('fill', specular, specular, 0.)
    offset = 0
    for index, level in enumerate(model.layout):
        color = _sample(cx, mirror, level, offset)
        offset += level[0] * level[1] * 3
        weight = cx.binary('offset', lod, -float(index))
        cx.issue('abs', weight, weight)
        cx.issue('neg', weight, weight)
        cx.issue('offset', weight, weight, 1.)
        _issue(cx, 'weight', color, color, weight)
        active = cx.binary('ge', weight, 2.**-149)
        updated = cx.binary('add', specular, color)
        for channel in range(3):
            cx.issue('copy_if', specular.cols(channel), updated.cols(channel), active)
        _math._release(cx, color, weight, active, updated)
    _math._release(cx, lod, *mirror)
    rgb = cx.temp(count, 3)
    cx.issue('fill', rgb, rgb, 0.)
    for channel in range(3):
        cx.issue('copy_if', rgb.cols(channel), fields['base_rgb'].cols(channel), hit)
    cx.issue('mul', rgb, rgb, diffuse)
    highlight = cx.temp(count, 3)
    _issue(cx, 'weight', highlight, specular, fields['mat_specular'])
    cx.issue('add', rgb, rgb, highlight)
    cx.release(highlight)
    for name, color in zip(BINDING.writes[:3], (diffuse, specular, rgb), strict=True):
        output = fields[name]
        cx.issue('fill', output, output, 0.)
        for channel in range(3):
            cx.issue('copy_if', output.cols(channel), color.cols(channel), hit)
        cx.release(color)
    cx.release(hit)


def build(m: EnvironmentSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    length = sum(height * width * 3 for height, width, _ in m.layout)
    widths = (3, 3, 1, 3, 1, 1, 9, length, 3, 3, 3, 1)
    for name, width in zip(BINDING.reads + BINDING.writes, widths, strict=True):
        rows = 1 if name in ('env_xmat', 'levels') else m.samples
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in ('valid', 'hit') else nl.float32)
    emit(cx, m)
    cx.instructions['DMA'] = len(widths)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(8, 12)]
        for index in range(4):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 8])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    inputs = (np.float32, np.float32, np.int32) + (np.float32,) * 5
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], inputs)


def environment_light(normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels):
    model, data = bind(normal, view, valid, base_rgb, mat_specular, roughness, env_xmat, levels)
    if valid.size:
        data = build(model).simulate(data)
    return data.diffuse, data.specular, data.rgb, data.hit
