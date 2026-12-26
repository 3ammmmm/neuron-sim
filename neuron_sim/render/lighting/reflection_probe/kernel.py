"""Runtime box projection and face-clamped reflection filtering on trn2."""

from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.texture.texture_mip_sample import kernel as texture_mip_sample
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class ReflectionProbe(NamedTuple):
    reflected: np.ndarray
    local_hit: np.ndarray
    direction: np.ndarray
    face: np.ndarray
    uv: np.ndarray
    weight: np.ndarray
    rgb: np.ndarray
    sampled: np.ndarray


BINDING = Binding('reflection_probe', ('pnt', 'normal', 'view', 'valid', 'fallback', 'probe_xpos', 'probe_xmat',
                                       'size', 'capture', 'blend', 'cubemaps', 'map_valid'),
                  ReflectionProbe._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class ProbeSpec:
    samples: int
    probes: int
    side: int
    byte: bool


def bind(pnt, normal, view, valid, probe_xpos, probe_xmat, size, capture, blend, cubemaps, fallback, *, map_valid=True):
    shape = valid.shape
    if not shape or any(field.shape != (*shape, 3) for field in (pnt, normal, view)):
        raise ValueError('expected matching world vectors and surface mask')
    if any(field.dtype != np.float32 for field in (pnt, normal, view)):
        raise TypeError('expected float32 world vectors')
    if valid.dtype != bool or np.asarray(map_valid).dtype != bool:
        raise TypeError('expected boolean masks')
    if (cubemaps.ndim != 5 or not cubemaps.shape[2]
            or cubemaps.shape[1:] != (6, cubemaps.shape[2], cubemaps.shape[2], 3)):
        raise ValueError('expected (P,6,N,N,3) with nonempty square faces')
    if cubemaps.dtype.kind != 'f' and cubemaps.dtype != np.uint8:
        raise TypeError('expected uint8 or floating point maps')
    envs, count = shape[0], len(cubemaps)
    spec = ProbeSpec(prod(shape[1:]), count, cubemaps.shape[2], cubemaps.dtype == np.uint8)

    def probes(value, *tail):
        array = np.asarray(value, np.float32)
        if tail and array.shape not in ((count, *tail), (1, count, *tail), (envs, count, *tail)):
            raise ValueError('expected one transform, size and capture per probe')
        return np.broadcast_to(array, (envs, count, *tail))

    outputs = [np.empty((*shape, *tail), dtype) for tail, dtype in (
        ((3,), np.float32), ((count, 3), np.float32), ((count, 3), np.float32), ((count,), np.int32),
        ((count, 2), np.float32), ((count,), np.float32), ((3,), np.float32), ((), bool))]
    return spec, _Data(envs, np.float32, pnt, normal, view, valid,
                       np.broadcast_to(np.asarray(fallback, np.float32), pnt.shape),
                       probes(probe_xpos, 3), probes(probe_xmat, 3, 3),
                       probes(size, 3), probes(capture, 3), probes(blend),
                       np.broadcast_to(cubemaps, (envs, *cubemaps.shape)),
                       np.broadcast_to(map_valid, (envs, count)), *outputs)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'expand':
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=source, engine=nisa.vector_engine)
        elif kind == 'maximum':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.maximum, engine=nisa.vector_engine)
        else:
            texture_mip_sample._execute(slots, (instruction,))


def emit(cx, model):
    """Emit all samples in parallel, streaming probe calculations in map order."""
    fields, samples, side = cx.fields, model.samples, model.side

    def scoped(function):
        def stage(*args):
            live = set(range(len(cx.shapes))) - cx.free
            result = function(*args)
            keep = (result,) if isinstance(result, _conv.Tile) else result
            for slot in set(range(len(cx.shapes))) - live - cx.free - {tile.slot for tile in keep}:
                cx.release(_conv.Tile(slot, 0, cx.shapes[slot][2], 0, cx.shapes[slot][3]))
            return result
        return stage

    def op(kind, left, right=None):
        if kind in ('min_cols', 'sum_cols'):
            result = cx.temp(samples, 1)
            cx.issue(kind, result, left)
            return result
        return cx.binary(kind, left, right)

    def custom(kind, src, arg=None, width=None):
        dst = cx.temp(samples, width or src.shape[1])
        cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
        engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1
        return dst

    def mul(left, right):
        return op('mul', left, right)

    def positive(value):
        return op('greater', value, zero)

    def reciprocal(value):
        inverse = emit_recip(cx, value)
        cx.issue('copy_if', inverse, value, custom('equal', op('abs', value), 1.))
        return inverse

    def finite(value):
        mask = custom('finite', value)
        return op('min_cols', mask) if value.shape[1] > 1 else mask

    def masked(mask, value):
        result = op('fill', value, 0.)
        for col in range(value.shape[1]):
            cx.issue('copy_if', result.cols(col), value.cols(col), mask)
        return result

    @scoped
    def unit(vector):
        magnitude = op('abs', vector)
        scale = custom('maximum', custom('maximum', magnitude.cols(0), magnitude.cols(1)), magnitude.cols(2))
        ok = mul(finite(vector), positive(scale))
        inverse = reciprocal(cx.select(ok, scale, 1.))
        scaled = custom('weight', masked(ok, vector), inverse)
        length2 = _math.emit_dot3(cx, scaled, scaled)
        factor = emit_rsqrt(cx, cx.select(ok, length2, 1.))
        cx.issue('copy_if', factor, one, custom('equal', length2, 1.))
        direction = custom('weight', scaled, factor)
        return direction, mul(ok, finite(direction))

    @scoped
    def address(direction):
        axis_x, axis_y, axis_z = (direction.cols(col) for col in range(3))
        magnitude = op('abs', direction)
        use_y = op('greater', magnitude.cols(1), magnitude.cols(0))
        major_xy = cx.select(use_y, axis_y, axis_x)
        use_z = op('greater', magnitude.cols(2), op('abs', major_xy))
        major = cx.select(use_z, axis_z, major_xy)
        negative = op('lt', major, 0.)
        face = op('add', negative, cx.select(use_z, op('fill', zero, 4.), op('scale', use_y, 2.)))
        horizontal = cx.select(use_y, axis_x, cx.select(negative, axis_z, op('neg', axis_z)))
        horizontal = cx.select(use_z, cx.select(negative, op('neg', axis_x), axis_x), horizontal)
        vertical = cx.select(use_y, cx.select(negative, op('neg', axis_z), axis_z), op('neg', axis_y))
        vertical = cx.select(use_z, op('neg', axis_y), vertical)
        magnitude = op('abs', major)
        inverse = reciprocal(cx.select(positive(magnitude), magnitude, 1.))
        coords = []
        for part in (horizontal, vertical):
            ratio = mul(part, inverse)
            edge = mul(positive(magnitude), custom('equal', op('sub', op('abs', part), magnitude), 0.))
            cx.issue('copy_if', ratio, cx.select(op('lt', part, 0.), op('neg', one), one), edge)
            coords.append(op('scale', op('offset', ratio, 1.), .5))
        return face, _math._join(cx, *coords)

    def axis(coord):
        limit = float(side - 1)
        position = custom('clamp', op('offset', op('scale', coord, float(side)), -.5), limit)
        rounded = cx.temp(samples, 1, nl.int32)
        cx.issue('copy', rounded, position)
        lower = op('sub', rounded, op('greater', rounded, position))
        return lower, custom('clamp', op('offset', lower, 1.), limit), op('sub', position, lower)

    def lerp(left, right, fraction):
        return op('add', custom('weight', left, op('sub', one, fraction)), custom('weight', right, fraction))

    @scoped
    def sample(index, face, uv):
        left, right, du = axis(uv.cols(0))
        top, bottom, dv = axis(uv.cols(1))
        origin = op('scale', op('offset', face, float(index * 6)), float(side * side))
        rows = []
        for row in (top, bottom):
            start = op('add', origin, op('scale', row, float(side)))
            pair = []
            for col in (left, right):
                base = op('scale', op('add', start, col), 3.)
                indices = cx.temp(samples, 3, nl.uint32)
                for channel in range(3):
                    cx.issue('offset', indices.cols(channel), base, float(channel))
                color = custom('lookup', fields['cubemaps'], indices, 3)
                pair.append(op('scale', color, 1. / 255) if model.byte else color)
                cx.release(indices)
            rows.append(lerp(*pair, du))
        return lerp(*rows, dv)

    @scoped
    def project(index):
        def expand(name):
            return custom('expand', fields[name].rows(index, 1))

        rotation, extent, width = expand('probe_xmat'), expand('size'), expand('blend')
        local = _math.emit_mat_t_vec(cx, rotation, op('sub', point, expand('probe_xpos')))
        ray = _math.emit_mat_t_vec(cx, rotation, fields['reflected'])
        margin = op('min_cols', op('sub', extent, op('abs', local)))
        inside = mul(active, expand('map_valid'))
        for check in (finite(extent), positive(op('min_cols', extent)), finite(width), op('ge', width, 0.),
                      finite(local), finite(ray), op('ge', margin, 0.)):
            inside = mul(inside, check)
        soft = positive(width)
        fade = custom('clamp', mul(margin, reciprocal(cx.select(soft, width, 1.))), 1.)
        cx.issue('copy_if', fade, one, op('ge', op('sub', margin, width), 0.))
        influence = cx.select(inside, cx.select(soft, fade, 1.), 0.)
        delta = op('sub', cx.select(op('lt', ray, 0.), op('neg', extent), extent), local)
        moving = op('greater', op('abs', ray), op('fill', ray, 0.))
        times = mul(delta, reciprocal(cx.select(moving, ray, 1.)))
        distance = op('min_cols', cx.select(moving, times, float('inf')))
        inside = mul(inside, finite(distance))
        distance = cx.select(inside, distance, 0.)
        hit = _math.emit_scale_add(cx, local, distance, ray)
        direction, usable = unit(op('sub', hit, expand('capture')))
        usable = mul(inside, mul(usable, positive(influence)))
        face, uv = address(masked(usable, direction))
        color = sample(index, face, uv)
        usable = mul(usable, finite(color))
        for name, value in (('local_hit', hit), ('direction', direction), ('uv', uv)):
            width = value.shape[1]
            cx.issue('copy', fields[name].cols(index * width, width), masked(usable, value))
        cx.issue('copy', fields['face'].cols(index), cx.select(usable, face, -1.))
        cx.issue('copy', fields['weight'].cols(index), cx.select(usable, influence, 0.))
        return masked(usable, color)

    zero = op('fill', fields['valid'], 0.)
    one = op('fill', zero, 1.)
    normal, normal_ok = unit(fields['normal'])
    eye, eye_ok = unit(fields['view'])
    active = mul(mul(normal_ok, eye_ok), mul(fields['valid'], finite(fields['pnt'])))
    twice = op('scale', _math.emit_dot3(cx, normal, eye), 2.)
    reflected = op('sub', custom('weight', normal, twice), eye)
    cx.issue('copy', fields['reflected'], masked(active, reflected))
    if not model.probes:
        cx.issue('copy', fields['rgb'], masked(active, fields['fallback']))
        cx.issue('fill', fields['sampled'], fields['sampled'], 0.)
        return
    point = masked(active, fields['pnt'])
    colors = [project(index) for index in range(model.probes)]
    total = op('sum_cols' if model.probes > 1 else 'copy', fields['weight'])
    inverse = reciprocal(custom('maximum', total, one))
    rgb = fields['rgb']
    cx.issue('fill', rgb, rgb, 0.)
    for index, color in enumerate(colors):
        weight = fields['weight'].cols(index)
        cx.issue('mul', weight, weight, inverse)
        cx.issue('add', rgb, rgb, custom('weight', color, weight))
    background = masked(mul(active, op('lt', total, 1.)), fields['fallback'])
    cx.issue('add', rgb, rgb, custom('weight', background, custom('maximum', zero, op('sub', one, total))))
    cx.issue('copy', fields['sampled'], positive(total))


def build(m: ProbeSpec, G=1) -> _conv.Kernel:
    samples, count = m.samples, m.probes
    if min(samples, m.side) < 1 or count < 0:
        raise ValueError('expected nonempty samples and faces and nonnegative probe count')
    cx = _conv.Context(G)
    layouts = dict(pnt=(samples, 3), normal=(samples, 3), view=(samples, 3), valid=(samples, 1),
                   fallback=(samples, 3), probe_xpos=(count, 3), probe_xmat=(count, 9), size=(count, 3),
                   capture=(count, 3), blend=(count, 1), cubemaps=(1, count * 18 * m.side**2), map_valid=(count, 1),
                   reflected=(samples, 3), local_hit=(samples, 3 * count), direction=(samples, 3 * count),
                   face=(samples, count), uv=(samples, 2 * count), weight=(samples, count),
                   rgb=(samples, 3), sampled=(samples, 1))
    reads = tuple(name for name in BINDING.reads if prod(layouts[name]))
    writes = tuple(name for name in BINDING.writes if prod(layouts[name]))
    for name in reads + writes:
        dtype = nl.int32 if name in ('valid', 'map_valid', 'face', 'sampled') else nl.float32
        cx.fields[name] = cx.temp(*layouts[name], dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(reads) + len(writes)

    @nki.jit
    def kernel(pnt, normal, view, valid, fallback, probe_xpos=None, probe_xmat=None, size=None, capture=None,
               blend=None, cubemaps=None, map_valid=None):
        inputs = (pnt, normal, view, valid, fallback, probe_xpos, probe_xmat, size, capture, blend, cubemaps, map_valid)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = []
        for index in range(len(reads), len(reads) + len(writes)):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    types = tuple(np.int32 if name in ('valid', 'map_valid') else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(reads)], types, input_names=reads, output_names=writes)


def reflection_probe(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    result = build(spec).simulate(data) if spec.samples else data
    return ReflectionProbe(*(getattr(result, name) for name in BINDING.writes))
