"""Runtime light projections and four-tap percentage-closer filtering."""

from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('shadow_filter', ('pnt', 'light_matrix', 'depth', 'bias', 'valid', 'light_valid'),
                  ('visibility', 'projected', 'texel_rc', 'passed'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class FilterSpec(NamedTuple):
    samples: int
    lights: int
    height: int
    width: int


class ShadowFilter(NamedTuple):
    visibility: np.ndarray
    projected: np.ndarray
    texel_rc: np.ndarray
    passed: np.ndarray


def bind(pnt, light_matrix, depth, bias, valid, *, light_valid=True):
    light_valid = np.asarray(light_valid)
    if valid.ndim < 1 or pnt.shape != (*valid.shape, 3):
        raise ValueError('expected one world point per sample')
    if pnt.dtype != np.float32 or valid.dtype != np.bool_ or light_valid.dtype != np.bool_:
        raise TypeError('expected float32 points and boolean masks')
    if depth.ndim not in (3, 4) or not min(depth.shape[-2:]):
        raise ValueError('expected nonempty depth maps')
    spec = FilterSpec(prod(valid.shape[1:]), *depth.shape[-3:])
    if light_matrix.ndim not in (3, 4) or light_matrix.shape[-3:] != (spec.lights, 4, 4):
        raise ValueError('expected one 4x4 matrix per light')
    lights = (valid.shape[0], spec.lights)
    shape = (*valid.shape, spec.lights)
    matrix = np.broadcast_to(np.asarray(light_matrix, np.float32), (*lights, 4, 4))
    maps = np.broadcast_to(np.asarray(depth, np.float32), (*lights, spec.height, spec.width))
    data = _Data(valid.shape[0], np.float32, pnt, matrix, maps, np.broadcast_to(np.asarray(bias, np.float32), lights),
                 valid, np.broadcast_to(light_valid, lights), np.empty(shape, np.float32), np.empty(shape, bool),
                 np.empty((*shape, 4, 2), np.int32), np.empty((*shape, 4), bool))
    return spec, data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'lte':
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=nl.less_equal,
                               engine=nisa.vector_engine)
        elif kind == 'clamp':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=0., op1=nl.minimum, operand1=right,
                               engine=nisa.vector_engine)
        elif kind == 'gather':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :], indices=indices[:, group, :, :])
        else:
            _conv.execute_ops(slots, (instruction,))


def _axis(cx, coord, size):
    cx.issue('offset', coord, coord, 1.)
    cx.issue('scale', coord, coord, size * .5)
    cx.issue('offset', coord, coord, -.5)
    rounded = cx.temp(*coord.shape, nl.int32)
    cx.issue('copy', rounded, coord)
    base = cx.binary('greater', rounded, coord)
    cx.issue('sub', base, rounded, base)
    cx.release(rounded)
    cx.issue('sub', coord, coord, base)
    return base


def _mix(cx, first, second, weight):
    result = cx.binary('sub', second, first)
    cx.issue('mul', result, result, weight)
    cx.issue('add', result, result, first)
    return result


def emit(cx, model):
    fields = cx.fields
    samples, lights, height, width = model

    def custom(kind, dst, src, arg=None):
        cx.ops.append((kind, dst.ref(), src.ref(), arg))
        engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
        cx.instructions[engine] += cx.G if kind == 'gather' else 1

    def expand(src):
        result = cx.temp(samples, 1)
        custom('expand', result, src)
        return result

    for light in range(lights):
        matrix = fields['light_matrix'].rows(light, 1)
        bias = expand(fields['bias'].rows(light, 1))
        mask = cx.binary('mul_rows', fields['valid'], fields['light_valid'].rows(light, 1))
        check = cx.temp(samples, 1)
        custom('finite', check, bias)
        cx.issue('mul', mask, mask, check)
        clip = []
        for axis in range(4):
            row = matrix.cols(4 * axis, 4)
            terms = [cx.binary('mul_rows', fields['pnt'].cols(component), row.cols(component))
                     for component in range(3)]
            terms.append(expand(row.cols(3)))
            cx.issue('add', terms[0], terms[0], terms[1])
            cx.issue('add', terms[2], terms[2], terms[3])
            cx.issue('add', terms[0], terms[0], terms[2])
            for term in terms[1:]:
                cx.release(term)
            clip.append(terms[0])
            custom('finite', check, terms[0])
            cx.issue('mul', mask, mask, check)
        divisor = clip.pop()
        cx.issue('fill', check, check, 0.)
        cx.issue('greater', check, divisor, check)
        cx.issue('mul', mask, mask, check)
        for coord in clip:
            cx.issue('abs', check, coord)
            custom('lte', check, check, divisor.ref())
            cx.issue('mul', mask, mask, check)
        cx.issue('copy', fields['projected'].cols(light), mask)
        cx.issue('lt', check, divisor, 2.**-126)
        factor = cx.binary('fill', divisor, 2.**24)
        scale = cx.select(check, factor, 1.)
        cx.release(factor)
        cx.issue('mul', divisor, divisor, scale)
        inverse = prim_recip.emit_recip_or(cx, divisor, mask, 0., seed=_ray_prim._exact_seed, steps=0)
        cx.release(divisor)
        for coord in clip:
            cx.issue('fill', check, check, 0.)
            cx.issue('copy_if', check, coord, mask)
            cx.issue('mul', check, check, scale)
            cx.issue('mul', coord, check, inverse)
        cx.release(scale)
        cx.release(inverse)
        dx, dy, receiver = clip
        cx.issue('offset', receiver, receiver, 1.)
        cx.issue('scale', receiver, receiver, .5)
        cx.issue('sub', receiver, receiver, bias)
        cx.release(bias)
        cx.issue('neg', dy, dy)
        top, left = _axis(cx, dy, height), _axis(cx, dx, width)
        indices = cx.temp(samples, 4, nl.uint32)
        address = cx.temp(samples, 1)
        for tap in range(4):
            for axis, (base, delta, size) in enumerate(((top, tap // 2, height), (left, tap % 2, width))):
                cx.issue('offset', check, base, float(delta))
                custom('clamp', check, check, float(size - 1))
                output = fields['texel_rc'].cols(8 * light + 2 * tap + axis)
                selected = cx.select(mask, check, -1.)
                cx.issue('copy', output, selected)
                cx.release(selected)
                if axis == 0:
                    cx.issue('scale', address, check, float(width))
                else:
                    cx.issue('add', indices.cols(tap), address, check)
        for tile in (address, top, left, check):
            cx.release(tile)
        depths = cx.temp(samples, 4)
        custom('gather', depths, fields['depth'].rows(light, 1), indices.ref())
        cx.release(indices)
        bits = cx.binary('ge', depths, 0.)
        bounds = cx.binary('le', depths, 1.)
        cx.issue('mul', bits, bits, bounds)
        cx.release(bounds)
        for tap in range(4):
            value = depths.cols(tap)
            custom('lte', value, receiver, value.ref())
            cx.issue('mul', value, value, mask)
        cx.issue('mul', bits, bits, depths)
        cx.issue('copy', fields['passed'].cols(4 * light, 4), bits)
        upper = _mix(cx, bits.cols(0), bits.cols(1), dx)
        lower = _mix(cx, bits.cols(2), bits.cols(3), dx)
        visibility = _mix(cx, upper, lower, dy)
        cx.issue('copy', fields['visibility'].cols(light), visibility)
        for tile in (mask, dx, dy, receiver, depths, bits, upper, lower, visibility):
            cx.release(tile)


def build(m: FilterSpec, G=1) -> _conv.Kernel:
    if min(m) < 1:
        raise ValueError('physical tiles require nonempty dimensions')
    cx = _conv.Context(G)
    samples, lights, height, width = m
    sizes = ((samples, 3), (lights, 16), (lights, height * width), (lights, 1), (samples, 1), (lights, 1),
             (samples, lights), (samples, lights), (samples, lights * 8), (samples, lights * 4))
    for index, (name, size) in enumerate(zip(BINDING.reads + BINDING.writes, sizes, strict=True)):
        cx.fields[name] = cx.temp(*size, nl.float32 if index < 7 else nl.int32)
    cx.instructions['DMA'] = len(sizes)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(pnt, light_matrix, depth, bias, valid, light_valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pnt, light_matrix, depth, bias, valid, light_valid)
        for index in range(6):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(6, 10)]
        for index in range(4):
            nisa.dma_copy(dst=outputs[index], src=slots[index + 6])
        return outputs[0], outputs[1], outputs[2], outputs[3]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:6])


def shadow_filter(pnt, light_matrix, depth, bias, valid, *, light_valid=True):
    spec, data = bind(pnt, light_matrix, depth, bias, valid, light_valid=light_valid)
    if data.visibility.size:
        data = build(spec).simulate(data)
    return ShadowFilter(*(getattr(data, name) for name in BINDING.writes))
