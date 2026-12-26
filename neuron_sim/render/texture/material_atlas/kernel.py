"""Runtime material and mip rectangle lookup for packed RGB atlases."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('material_atlas', ('pixels', 'rects', 'materials', 'matid', 'uv', 'lod', 'valid'),
                  ('values', 'texid', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_MODES = ('repeat', 'mirror', 'clamp')
_MATERIAL = 11
_RECT = 5


@dataclass(frozen=True)
class AtlasSpec:
    samples: int
    pixels: int
    textures: int
    levels: int
    materials: int


def bind(atlas, layout, bindings, constants, matid, uv, lod, valid):
    """Pack runtime records without resolving any query, level or texel."""
    shape = matid.shape
    if not shape or valid.shape != shape or lod.shape != shape or uv.shape != (*shape, 2):
        raise ValueError('expected matching sample shapes and final UV pair')
    if matid.dtype.kind not in 'iu' or valid.dtype != np.bool_ or uv.dtype != np.float32 or lod.dtype != uv.dtype:
        raise TypeError('expected integer IDs, boolean validity and float32 UV and LOD')
    if constants.shape != (len(bindings), 3, 3) or any(len(row) != 3 for row in bindings):
        raise ValueError('expected three channels per material')
    pixels = [np.arange(256, dtype=np.float32) / 255]
    offsets = []
    size = 256
    for image in atlas:
        if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
            raise ValueError('expected nonempty atlas triples')
        if image.dtype != np.uint8 and image.dtype.kind != 'f':
            raise TypeError('expected uint8 or floating atlas')
        offsets.append(size)
        pixels.append(image.reshape(-1))
        size += image.size
    levels = max(1, len(atlas))
    rects = np.ones((max(1, len(layout)), levels, _RECT), np.float32)
    for index, chain in enumerate(layout):
        if not 0 < len(chain) <= len(atlas):
            raise ValueError('expected a nonempty mip chain within atlas')
        for level, (top, left, height, width) in enumerate(chain):
            image = atlas[level]
            rows, cols = image.shape[:2]
            if min(top, left) < 0 or min(height, width) <= 0 or top + height > rows or left + width > cols:
                raise ValueError('rectangle outside atlas level')
            origin = offsets[level] + 3 * (top * cols + left)
            rects[index, level] = origin, cols, width, height, image.dtype == np.uint8
    materials = np.zeros((max(1, len(bindings)), 3, _MATERIAL), np.float32)
    materials[:, :, 0] = -1
    materials[:len(bindings), :, 8:] = constants
    for material, channels in enumerate(bindings):
        for channel, binding in enumerate(channels):
            if binding is not None:
                index, scale, offset, modes = binding
                if not 0 <= index < len(layout):
                    raise ValueError('unknown texture binding')
                materials[material, channel, :8] = (index, len(layout[index]) - 1, *scale, *offset,
                                                    *(_MODES.index(mode) for mode in modes))
    if matid.dtype.itemsize > 4 or matid.dtype == np.uint32:
        matid = matid.clip(0 if matid.dtype.kind == 'u' else -2147483648, 2147483647)

    def shared(table):
        return np.broadcast_to(table.reshape(-1), (shape[0], table.size))

    data = _Data(shape[0], np.float32, shared(np.concatenate(pixels, dtype=np.float32)), shared(rects),
                 shared(materials), matid, uv, lod, valid, np.empty((*shape, 3, 3), np.float32),
                 np.empty((*shape, 3), np.int64), np.empty((*shape, 3), bool))
    return AtlasSpec(prod(shape[1:]), size, len(layout), levels, len(bindings)), data


def _scoped(function):
    def emit_group(cx, *args):
        resident = set(range(len(cx.shapes))) - cx.free
        outputs = function(cx, *args)
        resident.update(tile.slot for tile in outputs)
        for slot in set(range(len(cx.shapes))) - cx.free - resident:
            rows, width = cx.shapes[slot][2:]
            cx.release(_conv.Tile(slot, 0, rows, 0, width))
        return outputs

    return emit_group


@_scoped
def emit(cx, model):
    """Use the three lanes of each query for independent material channels."""
    fields = cx.fields
    count = model.samples
    op = cx.binary
    select = cx.select

    def custom(kind, src, arg=None):
        dst = cx.temp(*(arg.shape if kind == 'lookup' else src.shape))
        engine = {'finite': 'Scalar', 'lookup': 'GpSimd', 'clamp': 'Vector'}[kind]
        cx.instructions[engine] += cx.G if kind == 'lookup' else 1
        cx.ops.append((kind, dst.ref(), src.ref(), arg.ref() if kind == 'lookup' else arg))
        return dst

    def gather(table, base, offset):
        indices = cx.temp(count, 3, nl.uint32)
        cx.issue('offset', indices, base, float(offset))
        result = custom('lookup', fields[table], indices)
        cx.release(indices)
        return result

    def expand(column):
        result = cx.temp(count, 3)
        for channel in range(3):
            cx.issue('copy', result.cols(channel), column)
        return result

    def floor(value):
        rounded = cx.temp(count, 3, nl.int32)
        cx.issue('copy', rounded, value)
        result = op('sub', rounded, op('greater', rounded, value))
        cx.release(rounded)
        return result

    def complement(value):
        return op('offset', op('neg', value), 1.)

    def blend(first, second, weight):
        return op('add', op('mul', first, complement(weight)), op('mul', second, weight))

    ids = fields['matid']
    ok = op('mul', fields['valid'], op('ge', ids, 0))
    ok = op('mul', ok, op('lt', ids, model.materials))
    finite = cx.temp(count, 1)
    cx.issue('min_cols', finite, custom('finite', fields['uv']))
    ok = op('mul', op('mul', ok, finite), custom('finite', fields['lod']))
    base = op('scale', select(ok, op('copy', ids), 0.), float(3 * _MATERIAL))
    address = cx.temp(count, 3)
    for channel in range(3):
        cx.issue('offset', address.cols(channel), base, float(channel * _MATERIAL))

    def material(offset):
        return gather('materials', address, offset)

    usable = expand(ok)
    texture = select(usable, material(0), -1.)
    sampled = op('ge', texture, 0.)
    cx.issue('copy', fields['texid'], texture)
    cx.issue('copy', fields['sampled'], sampled)
    colors = [material(8 + component) for component in range(3)]
    if model.textures:
        last = material(1)
        lod = custom('clamp', select(sampled, expand(fields['lod']), 0.), float(model.levels - 1))
        lod = select(op('greater', lod, last), last, lod)
        low = floor(lod)
        fraction = op('sub', lod, low)
        high = op('add', low, op('greater', last, low))
        chain = op('scale', select(sampled, texture, 0.), float(model.levels))

        @_scoped
        def transform(cx, axis):
            coord = expand(fields['uv'].cols(axis))
            coord = op('add', op('mul', select(sampled, coord, 0.), material(2 + axis)), material(4 + axis))
            mode = material(6 + axis)
            repeat = op('lt', mode, 1.)
            periodic = select(op('lt', op('abs', coord), 16777216.), coord, 0.)
            cycle = op('sub', periodic, floor(periodic))
            phase = op('sub', periodic, op('scale', floor(op('scale', periodic, .5)), 2.))
            mirror = select(op('le', phase, 1.), phase, op('offset', op('neg', phase), 2.))
            folded = select(op('ge', mode, 2.), custom('clamp', coord, 1.), mirror)
            return select(repeat, cycle, folded), repeat

        horizontal, vertical = transform(cx, 0), transform(cx, 1)

        @_scoped
        def taps(cx, transformed, size):
            coord, repeat = transformed
            edge = op('offset', size, -1.)
            position = op('offset', op('mul', coord, size), -.5)
            clipped = select(op('lt', position, 0.), op('scale', edge, 0.), position)
            clipped = select(op('greater', clipped, edge), edge, clipped)
            wrap = op('mul', repeat, op('ge', size, 2.))
            position = select(wrap, position, clipped)
            lower = floor(position)
            upper = op('offset', lower, 1.)
            first = select(op('lt', lower, 0.), edge, lower)
            second = select(op('greater', upper, edge), select(wrap, op('scale', edge, 0.), edge), upper)
            return first, second, op('sub', position, lower)

        @_scoped
        def level(cx, number):
            record = op('scale', op('add', chain, number), float(_RECT))
            origin, stride, width, height, byte = (gather('rects', record, field) for field in range(_RECT))
            left, right, du = taps(cx, horizontal, width)
            top, bottom, dv = taps(cx, vertical, height)
            corners = []
            for row in (top, bottom):
                start = op('mul', row, stride)
                for col in (left, right):
                    corners.append(op('add', origin, op('scale', op('add', start, col), 3.)))

            def read(corner, component):
                raw = gather('pixels', corner, component)
                normalized = gather('pixels', select(byte, raw, 0.), 0)
                return select(byte, normalized, raw)

            @_scoped
            def filter_component(cx, component):
                upper_left, upper_right, lower_left, lower_right = (read(corner, component) for corner in corners)
                return (blend(blend(upper_left, upper_right, du), blend(lower_left, lower_right, du), dv),)

            return [filter_component(cx, component)[0] for component in range(3)]

        lower, upper = level(cx, low), level(cx, high)
        for component in range(3):
            mixed = blend(lower[component], upper[component], fraction)
            mixed = select(op('le', fraction, 0.), lower[component], mixed)
            colors[component] = select(sampled, mixed, colors[component])
    for component, color in enumerate(colors):
        result = select(usable, color, 0.)
        for channel in range(3):
            cx.issue('copy', fields['values'].cols(3 * channel + component), result.cols(channel))
    return ()


def build(m: AtlasSpec, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    for name, width in [('pixels', m.pixels), ('rects', max(1, m.textures) * m.levels * _RECT),
                        ('materials', max(1, m.materials) * 3 * _MATERIAL)]:
        cx.fields[name] = cx.temp(1, width)
    for name, width in [('matid', 1), ('uv', 2), ('lod', 1), ('valid', 1), ('values', 9), ('texid', 3), ('sampled', 3)]:
        cx.fields[name] = cx.temp(m.samples, width, nl.float32 if name in ('uv', 'lod', 'values') else nl.int32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 10

    @nki.jit
    def kernel(pixels, rects, materials, matid, uv, lod, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (pixels, rects, materials, matid, uv, lod, valid)
        for index in range(7):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        texture_sample._execute(slots, ops)
        values = nl.ndarray(shapes[7], nl.float32, buffer=nl.shared_hbm)
        texid = nl.ndarray(shapes[8], nl.int32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=values, src=slots[7])
        nisa.dma_copy(dst=texid, src=slots[8])
        nisa.dma_copy(dst=sampled, src=slots[9])
        return values, texid, sampled

    types = (np.float32, np.float32, np.float32, np.int32, np.float32, np.float32, np.int32)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:7], types)


def sample_material_atlas(atlas, layout, bindings, constants, matid, uv, lod, valid):
    spec, data = bind(atlas, layout, bindings, constants, matid, uv, lod, valid)
    if matid.size:
        data = build(spec).simulate(data)
    return data.values, data.texid, data.sampled
