"""Oriented box decals, with layer-major receiver tiles and runtime atlas gathers."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.render.texture.texture_mip_sample import kernel as texture_mip_sample
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class SurfaceDecal(NamedTuple):
    material: np.ndarray
    world_normal: np.ndarray
    source: np.ndarray
    coverage: np.ndarray
    layer_alpha: np.ndarray


BINDING = Binding('surface_decal', ('position', 'normal', 'base', 'geomid', 'valid', 'world', 'visible', 'depth',
                                    'edge', 'opacity', 'object_mask', 'order', 'matid', 'lod', 'atlas', 'constants'),
                  SurfaceDecal._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class DecalSpec:
    samples: int
    layers: int
    objects: int
    images: tuple
    layout: tuple
    bindings: tuple


def bind(position, normal, material, geomid, valid, world, visible, depth, edge, opacity,
         object_mask, order, matid, lod, atlas, layout, bindings, constants):
    shape = valid.shape
    count = matid.size
    if not shape or geomid.shape != shape or position.shape != (*shape, 3) or normal.shape != position.shape:
        raise ValueError('expected matching receiver shapes')
    if material.shape != (*shape, 2, 3) or world.shape != (shape[0], count, 4, 4) or visible.shape != world.shape[:2]:
        raise ValueError('expected material pairs and per-instance transforms and visibility')
    if depth.shape != (count, 2) or any(row.shape != (count,) for row in (edge, opacity, order, matid, lod)):
        raise ValueError('expected per-layer settings')
    if object_mask.ndim != 2 or object_mask.shape[0] != count or not object_mask.shape[1]:
        raise ValueError('expected object_mask (D,G)')
    if any(mask.dtype != np.bool_ for mask in (valid, visible, object_mask)):
        raise TypeError('expected boolean masks')
    if any(ids.dtype.kind not in 'iu' for ids in (geomid, order, matid)):
        raise TypeError('expected integer indices')
    reals = (position, normal, material, world, depth, edge, opacity, lod, constants)
    if any(arg.dtype != np.float32 for arg in reals):
        raise TypeError('expected float32 inputs')
    if set(order.tolist()) != set(range(count)):
        raise ValueError('order must permute layer rows')
    if not all(np.isfinite(arg).all() for arg in (depth, edge, opacity)) or any(low > high for low, high in depth):
        raise ValueError('expected finite settings and ordered depth intervals')
    if any(width < 0 for width in edge) or any(not 0 <= alpha <= 1 for alpha in opacity):
        raise ValueError('invalid edge or opacity')
    if constants.shape != (len(bindings), 3, 3) or any(len(row) != 3 for row in bindings):
        raise ValueError('expected three channels per material')
    images = []
    for image in atlas:
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
            raise ValueError('expected nonempty RGB images')
        if image.dtype != np.uint8 and image.dtype.kind != 'f':
            raise TypeError('expected byte or floating atlas')
        images.append((*image.shape[:2], image.dtype == np.uint8))
    for chain in layout:
        if not 0 < len(chain) <= len(images):
            raise ValueError('invalid mip chain')
        for level, (top, left, height, width) in enumerate(chain):
            rows, cols, _ = images[level]
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > rows or left + width > cols:
                raise ValueError('rectangle outside atlas')

    def channel(entry):
        if entry is None:
            return None
        index, scale, offset, modes = entry
        if not 0 <= index < len(layout) or any(mode not in ('clamp', 'repeat', 'mirror') for mode in modes):
            raise ValueError('invalid texture binding')
        return index, tuple(scale), tuple(offset), tuple(modes)

    def shared(array):
        return np.broadcast_to(array, (shape[0], *array.shape))

    def ids(array):
        if array.dtype.itemsize > 4 or array.dtype == np.uint32:
            return array.clip(0 if array.dtype.kind == 'u' else -2147483648, 2147483647)
        return array

    spec = DecalSpec(prod(shape[1:]), count, object_mask.shape[1], tuple(images),
                     tuple(tuple(map(tuple, chain)) for chain in layout),
                     tuple(tuple(map(channel, row)) for row in bindings))
    pixels = np.concatenate([image.ravel() for image in atlas], dtype=np.float32) if images else np.zeros(1, np.float32)
    data = _Data(shape[0], np.float32, position, normal, material, ids(geomid), valid, world, visible,
                 shared(depth), shared(edge), shared(opacity), shared(object_mask), shared(order), shared(ids(matid)),
                 shared(lod), shared(pixels), shared(constants), np.empty_like(material), np.empty_like(normal),
                 np.empty(shape, np.int32), np.empty(shape, np.float32), np.empty((*shape, count), np.float32))
    return spec, data


@contextmanager
def _scope(cx):
    """Return scratch slots at the end of an emission stage, except explicit exports."""
    live = set(range(len(cx.shapes))) - cx.free
    keep = []
    yield keep
    for slot in set(range(len(cx.shapes))) - cx.free - live - {tile.slot for tile in keep}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def _op(cx, kind, src, arg=None):
    dst = cx.temp(*arg.shape) if kind == 'lookup' else cx.temp(*src.shape)
    cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if isinstance(arg, _conv.Tile) else arg))
    engine = {'finite': 'Scalar', 'lookup': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'lookup' else 1
    return dst


def _finite(cx, value):
    flags = _op(cx, 'finite', value)
    result = cx.temp(value.shape[0], 1)
    cx.issue('min_cols', result, flags)
    return result


def _expand(cx, value, samples):
    rows, width = value.shape
    result = cx.temp(rows * samples, width)
    ones = cx.binary('fill', result.rows(0, samples), 1.)
    for layer in range(rows):
        cx.issue('mul_rows', result.rows(layer * samples, samples), ones, value.rows(layer, 1))
    cx.release(ones)
    return result


def _repeat(cx, value, count):
    rows, width = value.shape
    result = cx.temp(rows * count, width)
    for layer in range(count):
        cx.issue('copy', result.rows(layer * rows, rows), value)
    return result


def _positive(cx, value):
    return cx.binary('lt', cx.binary('neg', value), 0.)


def _complement(cx, value):
    return cx.binary('offset', cx.binary('neg', value), 1.)


def _unit(cx, vector):
    square = _math.emit_dot3(cx, vector, vector)
    nonzero = _positive(cx, square)
    inverse = emit_rsqrt(cx, cx.select(nonzero, square, 1.))
    return _op(cx, 'weight', vector, inverse), inverse, nonzero


def _project(cx, spec):
    fields, op = cx.fields, cx.binary
    samples, layers = spec.samples, spec.layers
    finite_pose = _op(cx, 'finite', fields['world'])
    pose = cx.select(finite_pose, fields['world'], 0.)
    enabled = cx.temp(layers, 1)
    cx.issue('min_cols', enabled, finite_pose)
    cx.issue('mul', enabled, enabled, fields['visible'])
    axes, inverse = [], []
    for column in range(3):
        vector = cx.temp(layers, 3)
        for row in range(3):
            cx.issue('copy', vector.cols(row), pose.cols(4 * row + column))
        axis, factor, nonzero = _unit(cx, vector)
        axes.append(_expand(cx, axis, samples))
        inverse.append(_expand(cx, factor, samples))
        cx.issue('mul', enabled, enabled, nonzero)
    masks = _expand(cx, fields['object_mask'], samples)
    active = op('fill', masks.cols(0), 0.)
    for index in range(spec.objects):
        with _scope(cx):
            match = _op(cx, 'equal', fields['geomid'], float(index))
            cx.issue('copy_if', active, masks.cols(index), _repeat(cx, match, layers))
    surface = op('mul', fields['valid'], _finite(cx, fields['position']))
    cx.issue('mul', surface, surface, _finite(cx, fields['normal']))
    cx.issue('mul', active, active, _repeat(cx, surface, layers))
    lod = fields['lod']
    finite = _op(cx, 'finite', lod)
    cx.issue('mul', enabled, enabled, finite)
    for mask in (op('ge', fields['matid'], 0.), op('lt', fields['matid'], float(len(spec.bindings)))):
        cx.issue('mul', enabled, enabled, mask)
    cx.issue('mul', active, active, _expand(cx, enabled, samples))
    delta = _repeat(cx, fields['position'], layers)
    for row in range(3):
        cx.issue('sub', delta.cols(row), delta.cols(row), _expand(cx, pose.cols(4 * row + 3), samples))
    local = [op('mul', _math.emit_dot3(cx, delta, axis), factor) for axis, factor in zip(axes, inverse, strict=True)]
    geometric = _repeat(cx, _unit(cx, fields['normal'])[0], layers)
    facing = _op(cx, 'clamp', _math.emit_dot3(cx, geometric, axes[2]), 1.)
    margin = _op(cx, 'minimum', *[_complement(cx, op('abs', coord)) for coord in local[:2]])
    depth = _expand(cx, fields['depth'], samples)
    for distance in (margin, op('sub', local[2], depth.cols(0)), op('sub', depth.cols(1), local[2])):
        cx.issue('mul', active, active, op('ge', distance, 0.))
    edge = fields['edge']
    soft = _positive(cx, edge)
    slope = emit_recip(cx, cx.select(soft, edge, 1.))
    ramp = _op(cx, 'clamp', op('mul', margin, _expand(cx, slope, samples)), 1.)
    ramp = cx.select(_expand(cx, soft, samples), ramp, 1.)
    amount = op('mul', op('mul', _expand(cx, fields['opacity'], samples), facing), ramp)
    alpha = cx.select(active, amount, 0.)
    hit = _positive(cx, alpha)
    uv = [cx.select(hit, op('scale', op('offset', coord, 1.), .5), 0.) for coord in local[:2]]
    return alpha, *uv, _expand(cx, cx.select(finite, lod, 0.), samples), geometric, *axes[:2]


def _floor(cx, value):
    rounded = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', rounded, value)
    return cx.binary('sub', rounded, cx.binary('greater', rounded, value))


def _axis(cx, coord, size, mode):
    op = cx.binary
    limit = float(size - 1)
    if mode == 'mirror':
        phase = op('sub', coord, op('scale', _floor(cx, op('scale', coord, .5)), 2.))
        coord = _complement(cx, op('abs', op('offset', phase, -1.)))
    elif mode == 'repeat':
        coord = op('sub', coord, _floor(cx, coord))
    position = op('offset', op('scale', coord, float(size)), -.5)
    if mode != 'repeat' or size == 1:
        position = _op(cx, 'clamp', position, limit)
    base = _floor(cx, position)
    fraction = op('sub', position, base)
    next_index = op('offset', base, 1.)
    if mode == 'repeat':
        base = cx.select(op('ge', base, 0.), base, limit)
        next_index = cx.select(op('lt', next_index, float(size)), next_index, 0.)
    else:
        next_index = _op(cx, 'clamp', next_index, limit)
    return base, next_index, fraction


def _blend(cx, first, second, amount):
    return cx.binary('add', _op(cx, 'weight', first, _complement(cx, amount)), _op(cx, 'weight', second, amount))


def _filter(cx, spec, level, rect, coords, modes):
    top, left, height, width = rect
    _, stride, byte = spec.images[level]
    origin = sum(rows * cols for rows, cols, _ in spec.images[:level]) + top * stride + left
    col0, col1, horizontal = _axis(cx, coords[0], width, modes[0])
    row0, row1, vertical = _axis(cx, coords[1], height, modes[1])
    rows = []
    for row in (row0, row1):
        start = cx.binary('offset', cx.binary('scale', row, float(stride)), float(origin))
        pair = []
        for col in (col0, col1):
            address = cx.binary('scale', cx.binary('add', start, col), 3.)
            indices = cx.temp(address.shape[0], 3, nl.uint32)
            for channel in range(3):
                cx.issue('offset', indices.cols(channel), address, float(channel))
            pixel = _op(cx, 'lookup', cx.fields['atlas'], indices)
            if byte:
                pixel = cx.binary('scale', pixel, 1. / 255)
            pair.append(pixel)
        rows.append(_blend(cx, *pair, horizontal))
    return _blend(cx, *rows, vertical)


def _sample(cx, spec, binding, uv, lod):
    index, scale, offset, modes = binding
    coords = [cx.binary('offset', cx.binary('scale', coord, float(factor)), float(shift))
              for coord, factor, shift in zip(uv, scale, offset, strict=True)]
    chain = spec.layout[index]
    if len(chain) == 1:
        return _filter(cx, spec, 0, chain[0], coords, modes)
    level = _op(cx, 'clamp', lod, float(len(chain) - 1))
    result = cx.temp(level.shape[0], 3)
    cx.issue('fill', result, result, 0.)
    for number, rect in enumerate(chain):
        with _scope(cx):
            rgb = _filter(cx, spec, number, rect, coords, modes)
            weight = _complement(cx, cx.binary('abs', cx.binary('offset', level, -float(number))))
            total = cx.binary('add', result, _op(cx, 'weight', rgb, weight))
            _copy_rgb(cx, result, total, _positive(cx, weight))
    return result


def _copy_rgb(cx, dst, src, mask):
    for col in range(3):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _materials(cx, spec, uv, lod):
    count = spec.samples * spec.layers
    values = cx.temp(count, 9)
    cx.issue('fill', values, values, 0.)
    mapped = cx.binary('fill', lod, 0.)
    cache = {}
    for index, channels in enumerate(spec.bindings):
        match = _expand(cx, _op(cx, 'equal', cx.fields['matid'], float(index)), spec.samples)
        for channel, binding in enumerate(channels):
            start = channel * 3
            if binding is None:
                rgb = _expand(cx, cx.fields['constants'].rows(index, 1).cols(start, 3), count)
            else:
                if binding not in cache:
                    with _scope(cx) as keep:
                        cache[binding] = _sample(cx, spec, binding, uv, lod)
                        keep.append(cache[binding])
                rgb = cache[binding]
                if channel == 1:
                    cx.issue('add', mapped, mapped, match)
            _copy_rgb(cx, values.cols(start, 3), rgb, match)
    return values, mapped


def _frame(cx, geometric, first, second, rgb, mapped):
    op = cx.binary
    area = _math.emit_dot3(cx, _math.emit_cross(cx, first, second), geometric)
    perpendicular = _unit(cx, _math.emit_cross(cx, geometric, first))[0]
    tangent = _unit(cx, _math.emit_cross(cx, perpendicular, geometric))[0]
    sign = cx.select(op('lt', area, 0.), op('fill', area, -1.), 1.)
    local = op('offset', op('scale', rgb, 2.), -1.)
    along = _op(cx, 'weight', tangent, local.cols(0))
    across = _op(cx, 'weight', perpendicular, op('mul', sign, local.cols(1)))
    vector = op('add', op('add', along, across), _op(cx, 'weight', geometric, local.cols(2)))
    direction, _, nonzero = _unit(cx, vector)
    usable = op('greater', op('abs', area), op('fill', area, float(np.finfo(np.float32).eps)))
    for mask in (mapped, nonzero, _finite(cx, rgb)):
        cx.issue('mul', usable, usable, mask)
    return direction, usable


def _compose(cx, spec, alpha, values, direction, usable):
    fields, samples = cx.fields, spec.samples
    material, normal = fields['material'], fields['world_normal']
    source, coverage = fields['source'], fields['coverage']
    cx.issue('copy', material, fields['base'])
    cx.issue('copy', normal, fields['normal'])
    cx.issue('fill', source, source, -1.)
    cx.issue('fill', coverage, coverage, 0.)
    for layer in range(spec.layers):
        cx.issue('copy', fields['layer_alpha'].cols(layer), alpha.rows(layer * samples, samples))
    for rank in range(spec.layers):
        with _scope(cx):
            index = _expand(cx, fields['order'].rows(rank, 1), samples)
            record = cx.temp(samples, 11)
            cx.issue('fill', record, record, 0.)
            for layer in range(spec.layers):
                match = _op(cx, 'equal', index, float(layer))
                for start, field in ((0, alpha), (1, usable), (2, values.cols(0, 3)),
                                     (5, values.cols(6, 3)), (8, direction)):
                    part = field.rows(layer * samples, samples)
                    if part.shape[1] == 1:
                        cx.issue('copy_if', record.cols(start), part, match)
                    else:
                        _copy_rgb(cx, record.cols(start, 3), part, match)
            weight = record.cols(0)
            hit = _positive(cx, weight)
            for start in (0, 3):
                current = material.cols(start, 3)
                _copy_rgb(cx, current, _blend(cx, current, record.cols(2 + start, 3), weight), hit)
            mixed = _blend(cx, normal, record.cols(8, 3), weight)
            unit, _, nonzero = _unit(cx, mixed)
            apply = cx.binary('mul', cx.binary('mul', hit, record.cols(1)), nonzero)
            _copy_rgb(cx, normal, unit, apply)
            row_id = cx.temp(samples, 1, nl.int32)
            cx.issue('copy', row_id, index)
            cx.issue('copy_if', source, row_id, hit)
            cx.issue('mul', coverage, coverage, _complement(cx, weight))
            cx.issue('add', coverage, weight, coverage)


def emit(cx, model):
    with _scope(cx) as projected:
        projected.extend(_project(cx, model))
    alpha, horizontal, vertical, lod, geometric, first, second = projected
    with _scope(cx) as sampled:
        sampled.extend(_materials(cx, model, (horizontal, vertical), lod))
    values, mapped = sampled
    with _scope(cx) as frame:
        frame.extend(_frame(cx, geometric, first, second, values.cols(3, 3), mapped))
    _compose(cx, model, alpha, values, *frame)
    for tile in projected + sampled + frame:
        cx.release(tile)


def build(m: DecalSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    samples, layers = m.samples, m.layers
    if min(samples, layers, len(m.bindings)) < 1:
        raise ValueError('expected nonempty receiver, projector and material tables')
    pixels = max(1, sum(height * width * 3 for height, width, _ in m.images))
    layout = ((samples, 3), (samples, 3), (samples, 6), (samples, 1), (samples, 1), (layers, 16), (layers, 1),
              (layers, 2), (layers, 1), (layers, 1), (layers, m.objects), (layers, 1), (layers, 1), (layers, 1),
              (1, pixels), (len(m.bindings), 9), (samples, 6), (samples, 3), (samples, 1), (samples, 1),
              (samples, layers))
    integers = {'geomid', 'valid', 'visible', 'object_mask', 'order', 'matid', 'source'}
    for name, shape in zip(BINDING.reads + BINDING.writes, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in integers else nl.float32)
    emit(cx, m)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(layout)
    inputs = len(BINDING.reads)

    @nki.jit
    def kernel(position, normal, base, geomid, valid, world, visible, depth, edge, opacity, object_mask,
               order, matid, lod, atlas, constants):
        args = (position, normal, base, geomid, valid, world, visible, depth, edge, opacity, object_mask,
                order, matid, lod, atlas, constants)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        texture_mip_sample._execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm) for index in range(inputs, inputs + 5)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[inputs + index])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:inputs], dtypes)


def surface_decal(*args, **kwargs):
    spec, data = bind(*args, **kwargs)
    result = build(spec).simulate(data)
    return SurfaceDecal(*(getattr(result, name) for name in BINDING.writes))
