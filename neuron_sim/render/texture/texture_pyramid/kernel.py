"""Static atlas regions, runtime float32 RGB, packed finest-first mip chains."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('texture_pyramid', ('atlas',), ('rgb', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class Pyramid:
    shape: tuple
    origins: tuple
    layout: tuple
    addresses: tuple
    count: int

    @property
    def capacity(self):
        return max(8, (self.count + 7) // 8 * 8)


def bind(atlas, regions):
    """Bind one (H,W,3) atlas or a batch (E,H,W,3) with shared geometry."""
    if atlas.ndim == 3:
        atlas = atlas[None]
    if atlas.ndim != 4 or atlas.shape[-1] != 3 or not all(atlas.shape[1:3]):
        raise ValueError('expected nonempty RGB atlas')
    if atlas.dtype != np.float32:
        raise TypeError('expected float32 colors')
    nenv, rows, cols, _ = atlas.shape
    origins, layout, addresses = [], [], []
    count = 0
    for region in regions:
        if not all(isinstance(value, (int, np.integer)) for value in region):
            raise TypeError('expected integer region coordinates')
        top, left, height, width = map(int, region)
        if min(top, left) < 0 or min(height, width) < 1 or top + height > rows or left + width > cols:
            raise ValueError('region outside atlas or empty')
        origins.append(top * cols + left)
        sizes, offsets = [], []
        while True:
            sizes.append((height, width))
            offsets.append(count)
            count += height * width
            if height == width == 1:
                break
            height, width = max(1, height // 2), max(1, width // 2)
        layout.append(tuple(sizes))
        addresses.append(tuple(offsets))
    model = Pyramid((rows, cols), tuple(origins), tuple(layout), tuple(addresses), count)
    rgb = np.empty((nenv, model.capacity, 3), np.float32)
    valid = np.empty((nenv, model.capacity), bool)
    return model, _Data(nenv, np.float32, atlas, rgb, valid)


def _halve(cx, source, target, size, span, *, columns):
    """Filter entire columns or rows; odd footprints cover (m-i, m, i+1) units."""
    half = size // 2
    stride, step, pitch = (size, half, 1) if columns else (1, 1, span)
    for index in range(half):
        weights = (half - index, half, index + 1) if size % 2 else (half, half)
        for tap, weight in enumerate(weights):
            offset = (2 * index + tap) * pitch
            part = cx.temp(span, 3)
            block = source.rows(offset, (span - 1) * stride + 1)
            cx.ops.append(('strip', part.ref(), block.ref(), (stride, weight / size)))
            cx.instructions['Vector'] += 1
            if tap == 0:
                total = part
            else:
                cx.issue('add', total, total, part)
                cx.release(part)
        dest = target.rows(index * pitch, (span - 1) * step + 1)
        cx.ops.append(('store', dest.ref(), total.ref(), step))
        cx.instructions['Vector'] += 1
        cx.release(total)


def emit(cx, model):
    atlas, rgb, valid = (cx.fields[name] for name in ('atlas', 'rgb', 'valid'))
    if model.count:
        mask = valid.rows(0, model.count)
        cx.issue('fill', mask, mask, 1)
    if model.count < model.capacity:
        for field in (rgb, valid):
            tail = field.rows(model.count, model.capacity - model.count)
            cx.issue('fill', tail, tail, 0)
    for origin, sizes, offsets in zip(model.origins, model.layout, model.addresses, strict=True):
        height, width = sizes[0]
        level = rgb.rows(offsets[0], height * width)
        for row in range(height):
            cx.issue('copy', level.rows(row * width, width), atlas.rows(origin + row * model.shape[1], width))
        for (rows, cols), offset in zip(sizes[1:], offsets[1:], strict=True):
            target = rgb.rows(offset, rows * cols)
            if width > 1:
                horizontal = cx.temp(height * cols, 3) if height > 1 else target
                _halve(cx, level, horizontal, width, height, columns=True)
            else:
                horizontal = level
            if height > 1:
                _halve(cx, horizontal, target, height, cols, columns=False)
                if width > 1:
                    cx.release(horizontal)
            height, width, level = rows, cols, target


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, source, arg = instruction
        if kind == 'strip':
            stride, weight = arg
            block = _conv._view(slots, source)
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=block[:, :, ::stride, :],
                               op0=nl.multiply, operand0=weight, engine=nisa.vector_engine)
        elif kind == 'store':
            block = _conv._view(slots, dest)
            nisa.tensor_copy(dst=block[:, :, ::arg, :], src=_conv._view(slots, source), engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m: Pyramid, G=1) -> _conv.Kernel:
    cx = _conv.Context(G)
    cx.fields['atlas'] = cx.temp(m.shape[0] * m.shape[1], 3)
    cx.fields['rgb'] = cx.temp(m.capacity, 3)
    cx.fields['valid'] = cx.temp(m.capacity, 1, nl.int32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = 3

    @nki.jit
    def kernel(atlas):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=atlas)
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[1], nl.float32, buffer=nl.shared_hbm)
        valid = nl.ndarray(shapes[2], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[1])
        nisa.dma_copy(dst=valid, src=slots[2])
        return rgb, valid

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak, kernel, shapes[:1])
