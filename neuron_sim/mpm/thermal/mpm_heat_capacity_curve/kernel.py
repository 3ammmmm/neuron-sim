"""Standalone particle calorimetry on runtime, piecewise-linear material curves."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class HeatCapacityCurve(NamedTuple):
    knot_enthalpy: np.ndarray
    initial_specific_enthalpy: np.ndarray
    specific_enthalpy: np.ndarray
    segment: np.ndarray
    particle_temperature: np.ndarray
    initial_energy: np.ndarray
    particle_heat: np.ndarray
    particle_energy: np.ndarray
    external_heat: np.ndarray


BINDING = Binding('mpm_heat_capacity_curve',
                  ('mass', 'temperature', 'heat', 'material', 'valid', 'knot_temperature', 'specific_heat',
                   'reference_temperature', 'reference_enthalpy'), HeatCapacityCurve._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes)


class _Anchor(NamedTuple):
    temperature: _conv.Tile
    capacity: _conv.Tile
    slope: _conv.Tile
    cumulative: _conv.Tile


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op == 'equal_scalar':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('equal', 'at_least'):
            func = nl.equal if op == 'equal' else nl.greater_equal
            nisa.tensor_tensor(dst=dst, data1=src, data2=_conv._view(slots, right), op=func, engine=nisa.vector_engine)
        elif op == 'material_copy':
            nisa.tensor_copy_predicated(dst=dst, src=src.broadcast(3, dst.shape[3]),
                                        predicate=_conv._view(slots, right).view(nl.uint32))
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _op(cx, name, source, other=None):
    result = cx.temp(*source.shape)
    operand = other.ref() if isinstance(other, _conv.Tile) else other
    cx.ops.append((name, result.ref(), source.ref(), operand))
    cx.instructions['Vector'] += 1
    return result


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _locate(cx, curve, value, origin=None):
    """Scan right-inclusive hits; below the table use knot zero with zero slope."""
    first = curve[0]
    anchor = _Anchor(cx.binary('copy', first.temperature), cx.binary('copy', first.capacity),
                     cx.binary('fill', value, 0.), cx.binary('copy', first.cumulative))
    index = cx.binary('fill', value, -1.)
    for knot in curve:
        boundary = knot.temperature if origin is None else cx.binary('sub', knot.cumulative, origin)
        hit = _op(cx, 'at_least', value, boundary)
        if origin is not None:
            cx.release(boundary)
        cx.issue('add', index, index, hit)
        for target, source in zip(anchor, knot, strict=True):
            cx.issue('copy_if', target, source, hit)
        cx.release(hit)
    return index, anchor


def _integrate(cx, anchor, temperature):
    delta = cx.binary('sub', temperature, anchor.temperature)
    change = cx.binary('mul', anchor.slope, delta)
    local = cx.binary('add', anchor.capacity, change)
    cx.issue('scale', change, change, .5)
    cx.issue('add', change, anchor.capacity, change)
    cx.issue('mul', change, delta, change)
    cx.release(delta)
    return change, local


def _tables(cx, knots, capacity, ref_temp, ref_enthalpy):
    materials, count = knots.shape
    left, right = knots.cols(0, count - 1), knots.cols(1, count - 1)
    low, high = capacity.cols(0, count - 1), capacity.cols(1, count - 1)
    width = cx.binary('sub', right, left)
    slope = _divide(cx, cx.binary('sub', high, low), width)
    area = cx.binary('add', low, high)
    cx.issue('mul', area, width, area)
    cx.issue('scale', area, area, .5)
    zero = cx.binary('fill', ref_temp, 0.)
    cumulative = zero
    curve = []
    for col in range(count):
        if col:
            cumulative = cx.binary('add', cumulative, area.cols(col - 1))
        gradient = slope.cols(col) if col < count - 1 else zero
        curve.append(_Anchor(knots.cols(col), capacity.cols(col), gradient, cumulative))
    _, reference = _locate(cx, curve, ref_temp)
    partial, _ = _integrate(cx, reference, ref_temp)
    base = cx.binary('sub', ref_enthalpy, partial)
    table = cx.temp(materials, count)
    for col, knot in enumerate(curve):
        dest = table.cols(col)
        cx.issue('sub', dest, knot.cumulative, reference.cumulative)
        cx.issue('add', dest, base, dest)
    return curve, table


def _gather(cx, material, fields):
    masks = [cx.binary('fill', material, 1.)]
    masks.extend(_op(cx, 'equal_scalar', material, row) for row in range(1, fields[0].shape[0]))
    selected = []
    for field in fields:
        dest = cx.binary('fill', material, 0.)
        for row, mask in enumerate(masks):
            cx.ops.append(('material_copy', dest.ref(), field.rows(row, 1).ref(), mask.ref()))
            cx.instructions['Vector'] += 1
        selected.append(dest)
    for mask in masks:
        cx.release(mask)
    return selected


def _invert(cx, target, same, temperature, local, increment, offset):
    excess = cx.select(same, increment, offset)
    capacity = cx.select(same, local, target.capacity)
    base = cx.select(same, temperature, target.temperature)
    twice = cx.binary('scale', excess, 2.)
    radicand = cx.binary('mul', target.slope, twice)
    cx.issue('add', radicand, cx.binary('mul', capacity, capacity), radicand)
    positive = cx.binary('greater', radicand, cx.binary('fill', radicand, 0.))
    safe = cx.select(positive, radicand, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, value: ctx.binary('rsqrt_exact', value), steps=0)
    final_capacity = cx.select(positive, cx.binary('mul', safe, inverse), 0.)
    delta = _divide(cx, twice, cx.binary('add', capacity, final_capacity))
    final = cx.binary('add', base, delta)
    return cx.select(_op(cx, 'equal_scalar', offset, 0.), target.temperature, final)


def emit(cx):
    mass, temp, heat, material, valid, knots, capacity, ref_temp, ref_h = (cx.fields[key] for key in BINDING.reads)
    curve, table = _tables(cx, knots, capacity, ref_temp, ref_h)
    fields = [field for knot in curve for field in knot]
    fields.extend(table.cols(col) for col in range(len(curve)))
    selected = _gather(cx, material, fields)
    particles = [_Anchor(*selected[4 * col:4 * col + 4]) for col in range(len(curve))]
    active = cx.binary('greater', mass, cx.binary('fill', mass, 0.))
    active = cx.select(valid, active, 0.)
    weight = cx.select(active, mass, 0.)
    received = cx.select(active, heat, 0.)
    temperature = cx.select(active, temp, 0.)
    source, first = _locate(cx, particles, temperature)
    partial, local = _integrate(cx, first, temperature)
    enthalpies = selected[-len(curve):]
    start = cx.binary('copy', enthalpies[0])
    for col, value in enumerate(enthalpies[1:], 1):
        cx.issue('copy_if', start, value, _op(cx, 'equal_scalar', source, float(col)))
    cx.issue('add', start, start, partial)
    initial = cx.select(active, start, 0.)
    increment = _divide(cx, received, cx.select(active, mass, 1.))
    updated = cx.binary('add', initial, increment)
    relative = cx.binary('add', partial, increment)
    index, target = _locate(cx, particles, relative, first.cumulative)
    offset = cx.binary('sub', relative, cx.binary('sub', target.cumulative, first.cumulative))
    same = _op(cx, 'equal', source, index)
    final = _invert(cx, target, same, temperature, local, increment, offset)
    segment = cx.temp(*mass.shape, nl.int32)
    cx.issue('copy', segment, cx.select(active, index, -2.))
    total = cx.temp(1, 1)
    cx.issue('sum_cols', total, received)
    committed = cx.select(_op(cx, 'equal_scalar', received, 0.), temp, final)
    cx.fields.update(knot_enthalpy=table, initial_specific_enthalpy=initial, specific_enthalpy=updated,
                     segment=segment, particle_temperature=committed,
                     initial_energy=cx.binary('mul', weight, initial), particle_heat=received,
                     particle_energy=cx.binary('mul', weight, updated), external_heat=total)


def build(m=None, G=1, *, nparticle, nmaterial, nknot):
    sizes = nparticle, nmaterial, nknot
    if any(type(size) is not int or size < 1 for size in sizes) or nknot < 2:
        raise ValueError('expected positive dimensions and at least two knots')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nparticle=nparticle, nmaterial=nmaterial, nknot=nknot))
    cx = _conv.Context(G)
    tails = [(1, nparticle)] * 5 + [(nmaterial, nknot)] * 2 + [(nmaterial, 1)] * 2
    for name, tail in zip(BINDING.reads, tails, strict=True):
        cx.fields[name] = cx.temp(*tail, nl.int32 if name in ('material', 'valid') else nl.float32)
    emit(cx)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(tails) + len(outputs)

    @nki.jit
    def kernel(mass, temperature, heat, material, valid, knots, capacity, ref_temp, ref_h):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (mass, temperature, heat, material, valid, knots, capacity, ref_temp, ref_h)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    dtypes = (np.float32,) * 3 + (np.int32,) * 2 + (np.float32,) * 4
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(tails)], dtypes)


def run(mass, temperature, heat, material, valid, knot_temperature, specific_heat,
        reference_temperature, reference_enthalpy):
    shared = knot_temperature, specific_heat, reference_temperature, reference_enthalpy
    if any(field.dtype != np.float32 for field in (mass, temperature, heat, *shared)):
        raise TypeError('expected float32 inputs')
    if material.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer material and boolean valid')
    if mass.ndim != 2 or any(field.shape != mass.shape for field in (temperature, heat, material, valid)):
        raise ValueError('expected matching (env, particle) arrays')
    if knot_temperature.ndim != 2 or specific_heat.shape != knot_temperature.shape:
        raise ValueError('expected matching material tables')
    materials, knots = knot_temperature.shape
    if any(field.shape != (materials,) for field in shared[2:]) or not all(np.isfinite(item).all() for item in shared):
        raise ValueError('expected finite material data and one reference per material')
    if (knot_temperature[:, 1:] <= knot_temperature[:, :-1]).any() or (specific_heat <= 0).any():
        raise ValueError('expected increasing knots and positive specific heat')
    active = valid & (mass > 0)
    if not np.isfinite(mass[valid]).all() or any(not np.isfinite(field[active]).all() for field in (temperature, heat)):
        raise ValueError('expected finite active particles')
    if (material[active] < 0).any() or (material[active] >= materials).any():
        raise ValueError('invalid material index')
    nenv, particles = mass.shape
    if not nenv:
        raise ValueError('expected at least one environment')
    kernel = build(nparticle=particles, nmaterial=materials, nknot=knots)
    tables = [np.broadcast_to(field, (nenv, *field.shape)) for field in shared]
    outputs = [np.empty_like(tables[0]), *(np.empty_like(mass, np.int32 if name == 'segment' else np.float32)
                                          for name in BINDING.writes[1:-1]), np.empty(nenv, np.float32)]
    data = _Data(nenv, np.float32, mass, temperature, heat, material, valid, *tables, *outputs)
    result = kernel.simulate(data)
    return HeatCapacityCurve(result.knot_enthalpy[0], *(getattr(result, name) for name in BINDING.writes[1:]))
