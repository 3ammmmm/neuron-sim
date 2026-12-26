"""World-space probe sampling with eight runtime addresses per surface."""

from dataclasses import dataclass
from itertools import product
from math import isfinite, prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('light_probe_grid', ('origin', 'spacing', 'coeff', 'probe_valid', 'occlusion',
                                       'position', 'normal', 'valid'), ('rgb', 'sampled'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class ProbeSpec:
    grid: tuple[int, int, int]
    samples: int


def bind(origin, spacing, coeff, probe_valid, occlusion, position, normal, valid):
    """Keep only lattice dimensions and surface count static."""
    if any(field.dtype != np.float32 for field in (origin, spacing, coeff, occlusion, position, normal)):
        raise TypeError('expected float32 inputs')
    if probe_valid.dtype != bool or valid.dtype != bool:
        raise TypeError('expected boolean masks')
    if not valid.ndim or position.shape != (*valid.shape, 3) or normal.shape != position.shape:
        raise ValueError('expected matching XYZ surfaces')
    if origin.shape != (3,) or spacing.shape != (3,) or not all(map(isfinite, origin)) or not all(
        isfinite(step) and step > 0 for step in spacing
    ):
        raise ValueError('expected finite origin and positive finite spacing')
    nenv = valid.shape[0]
    grid = probe_valid.shape
    if len(grid) not in (3, 4) or not all(grid[-3:]) or (len(grid) == 4 and grid[0] != nenv):
        raise ValueError('expected a shared or per-environment lattice')
    if coeff.shape != (*grid, 4, 3) or occlusion.shape != grid:
        raise ValueError('inconsistent probe fields')
    shape = (nenv, *grid[-3:])
    data = _Data(nenv, np.float32, np.broadcast_to(origin, (nenv, 3)), np.broadcast_to(spacing, (nenv, 3)),
                 np.broadcast_to(coeff, (*shape, 4, 3)), np.broadcast_to(probe_valid, shape),
                 np.broadcast_to(occlusion, shape), position, normal, valid,
                 np.empty_like(position), np.empty_like(valid))
    return ProbeSpec(grid[-3:], prod(valid.shape[1:])), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if kind == 'gather':
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :], indices=indices[:, group, :, :])
        elif kind == 'finite':
            nisa.activation(dst=dst, data=src, op=nl.is_finite)
        elif kind == 'maximum':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.max, axis=(3,), engine=nisa.vector_engine)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(right, dst.shape[right]), engine=nisa.vector_engine)
        elif kind == 'clamp':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.maximum, operand0=0., op1=nl.minimum, operand1=right,
                               engine=nisa.vector_engine)
        elif kind in ('equal', 'lte'):
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right),
                               op=nl.equal if kind == 'equal' else nl.less_equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def _op(cx, kind, dst, src, arg=None):
    cx.ops.append((kind, dst.ref(), src.ref(), arg))
    engine = {'finite': 'Scalar', 'gather': 'GpSimd'}.get(kind, 'Vector')
    cx.instructions[engine] += cx.G if kind == 'gather' else 1


def _inverse(cx, value):
    return cx.binary('recip_exact', value)


def _reduce(cx, kind, value):
    reduced = cx.temp(value.shape[0], 1)
    cx.issue(kind, reduced, value)
    return reduced


def _unit(cx, ok):
    normal = cx.fields['normal']
    finite = cx.temp(*normal.shape)
    _op(cx, 'finite', finite, normal)
    safe = cx.select(finite, normal, 0.)
    good = _reduce(cx, 'min_cols', finite)
    cx.release(finite)
    magnitude = cx.binary('abs', safe)
    scale = cx.temp(*ok.shape)
    _op(cx, 'maximum', scale, magnitude)
    cx.release(magnitude)
    zero = cx.binary('fill', scale, 0.)
    positive = cx.binary('greater', scale, zero)
    cx.release(zero)
    cx.issue('mul', good, good, positive)
    cx.release(positive)
    cx.issue('mul', ok, ok, good)
    divisor = cx.select(good, scale, 1.)
    cx.release(scale)
    cx.release(good)
    expanded = cx.temp(*normal.shape)
    _op(cx, 'expand', expanded, divisor, 3)
    cx.release(divisor)
    unit = emit_div(cx, safe, expanded, seed=_inverse, steps=0)
    cx.release(safe)
    cx.release(expanded)
    squares = cx.binary('mul', unit, unit)
    norm2 = _reduce(cx, 'sum_cols', squares)
    cx.release(squares)
    denom = cx.select(ok, norm2, 1.)
    cx.release(norm2)
    inverse = emit_rsqrt(cx, denom)
    cx.release(denom)
    for axis in range(3):
        cx.issue('mul', unit.cols(axis), unit.cols(axis), inverse)
    cx.release(inverse)
    return unit


def _corners(cx, grid, ok):
    points = cx.fields['position']
    origin, spacing, last = (cx.temp(*points.shape) for _ in range(3))
    _op(cx, 'expand', origin, cx.fields['origin'], 2)
    _op(cx, 'expand', spacing, cx.fields['spacing'], 2)
    for axis, size in enumerate(grid):
        cx.issue('fill', last.cols(axis), last.cols(axis), float(size - 1))
    end = cx.binary('mul', last, spacing)
    cx.issue('add', end, end, origin)
    inside, mask = cx.temp(*points.shape), cx.temp(*points.shape)
    _op(cx, 'finite', inside, points)
    _op(cx, 'lte', mask, origin, points.ref())
    cx.issue('mul', inside, inside, mask)
    _op(cx, 'lte', mask, points, end.ref())
    cx.issue('mul', inside, inside, mask)
    _op(cx, 'equal', mask, points, end.ref())
    cx.release(end)
    cx.issue('min_cols', ok, inside)
    cx.issue('mul', ok, ok, cx.fields['valid'])
    delta = cx.select(inside, points, origin)
    cx.release(inside)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    frac = emit_div(cx, delta, spacing, seed=_inverse, steps=0)
    cx.release(delta)
    cx.release(spacing)
    cx.issue('copy_if', frac, last, mask)
    cx.release(mask)
    cx.release(last)
    for axis, size in enumerate(grid):
        _op(cx, 'clamp', frac.cols(axis), frac.cols(axis), float(size - 1))
    rounded = cx.temp(*points.shape, nl.int32)
    cx.issue('copy', rounded, frac)
    base = cx.binary('greater', rounded, frac)
    cx.issue('sub', base, rounded, base)
    cx.release(rounded)
    cx.issue('sub', frac, frac, base)
    low = cx.binary('fill', frac, 1.)
    cx.issue('sub', low, low, frac)
    high = cx.binary('offset', base, 1.)
    for axis, size in enumerate(grid):
        _op(cx, 'clamp', high.cols(axis), high.cols(axis), float(size - 1))
        for tile in (base, high):
            cx.issue('scale', tile.cols(axis), tile.cols(axis), float(prod(grid[axis + 1:])))
    address, weight = cx.temp(points.shape[0], 8), cx.temp(points.shape[0], 8)
    for corner, bits in enumerate(product((0, 1), repeat=3)):
        for out, kind, choices in ((address, 'add', (base, high)), (weight, 'mul', (low, frac))):
            components = [choices[bit].cols(axis) for axis, bit in enumerate(bits)]
            col = out.cols(corner)
            cx.issue(kind, col, components[0], components[1])
            cx.issue(kind, col, col, components[2])
    for tile in (base, high, low, frac):
        cx.release(tile)
    return address, weight


def emit(cx, model):
    """Reduce the eight corners independently in each surface row."""
    rgb, sampled = cx.fields['rgb'], cx.fields['sampled']
    ok = cx.temp(model.samples, 1)
    address, weight = _corners(cx, model.grid, ok)
    unit = _unit(cx, ok)
    indices = cx.temp(*address.shape, nl.uint32)
    cx.issue('copy', indices, address)
    visible, valid = cx.temp(*address.shape), cx.temp(*address.shape)
    _op(cx, 'gather', visible, cx.fields['occlusion'], indices.ref())
    _op(cx, 'gather', valid, cx.fields['probe_valid'], indices.ref())
    cx.issue('scale', visible, visible, -1.)
    cx.issue('offset', visible, visible, 1.)
    cx.issue('mul', weight, weight, visible)
    cx.release(visible)
    effective = cx.binary('fill', weight, 0.)
    active = cx.binary('greater', weight, effective)
    cx.issue('mul', active, active, valid)
    cx.release(valid)
    cx.issue('copy_if', effective, weight, active)
    cx.release(weight)
    total = _reduce(cx, 'sum_cols', effective)
    empty = cx.binary('fill', total, 0.)
    supported = cx.binary('greater', total, empty)
    cx.release(empty)
    cx.issue('mul', ok, ok, supported)
    cx.release(supported)
    cx.issue('copy', sampled, ok)
    inverse = emit_recip_or(cx, total, ok, 0., seed=_inverse, steps=0)
    cx.release(total)
    cx.issue('scale', address, address, 12.)
    basis = [cx.temp(*address.shape) for _ in range(3)]
    for axis, component in enumerate(basis):
        _op(cx, 'expand', component, unit.cols(axis), 3)
    cx.release(unit)
    term, incoming = cx.temp(*address.shape), cx.temp(*address.shape)
    cx.issue('fill', rgb, rgb, 0.)
    for channel in range(3):
        for row in (1, 2, 3, 0):
            cx.issue('offset', indices, address, float(3 * row + channel))
            _op(cx, 'gather', term, cx.fields['coeff'], indices.ref())
            if row:
                cx.issue('mul', term, term, basis[row - 1])
            if row == 1:
                cx.issue('copy', incoming, term)
            else:
                cx.issue('add', incoming, incoming, term)
        cx.issue('mul', incoming, incoming, effective)
        cx.issue('fill', term, term, 0.)
        cx.issue('copy_if', term, incoming, active)
        value = _reduce(cx, 'sum_cols', term)
        cx.issue('mul', value, value, inverse)
        cx.issue('copy_if', rgb.cols(channel), value, ok)
        cx.release(value)
    for tile in (ok, address, indices, effective, active, inverse, *basis, term, incoming):
        cx.release(tile)


def build(m: ProbeSpec, G=1) -> _conv.Kernel:
    if m.samples < 1 or min(m.grid) < 1:
        raise ValueError('empty physical tile')
    cx = _conv.Context(G)
    count = prod(m.grid)
    sizes = ((1, 3), (1, 3), (1, count * 12), (1, count), (1, count),
             (m.samples, 3), (m.samples, 3), (m.samples, 1), (m.samples, 3), (m.samples, 1))
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('valid', 'sampled') else nl.float32)
    emit(cx, m)
    cx.instructions['DMA'] = len(sizes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(origin, spacing, coeff, probe_valid, occlusion, position, normal, valid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (origin, spacing, coeff, probe_valid, occlusion, position, normal, valid)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[8], nl.float32, buffer=nl.shared_hbm)
        sampled = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[8])
        nisa.dma_copy(dst=sampled, src=slots[9])
        return rgb, sampled

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], (np.float32,) * 7 + (np.int32,))


def light_probe_grid(origin, spacing, coeff, probe_valid, occlusion, position, normal, valid):
    model, data = bind(origin, spacing, coeff, probe_valid, occlusion, position, normal, valid)
    if valid.size:
        data = build(model).simulate(data)
    return data.rgb, data.sampled
