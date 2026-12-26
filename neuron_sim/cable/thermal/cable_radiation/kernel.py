"""Radiation exchange on a static cable graph with dynamic geometry and zones."""

from math import pi
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableRadiation(NamedTuple):
    area: np.ndarray
    zone_power: np.ndarray
    endpoint_power: np.ndarray
    node_heat: np.ndarray
    external_heat: np.ndarray
    boundary_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cable_radiation', ('position', 'radius', 'temperature', 'emissivity', 'radiation_temperature',
                                      'visibility', 'heat_capacity', 'dt', 'fixed'), CableRadiation._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:-1])


def _area(cx, start, end):
    first = _conv.gather_static(cx, cx.fields['position'], start)
    delta = _conv.gather_static(cx, cx.fields['position'], end)
    cx.issue('sub', delta, delta, first)
    cx.release(first)
    cx.issue('mul', delta, delta, delta)
    square = cx.binary('add', delta.cols(0), delta.cols(1))
    cx.issue('add', square, square, delta.cols(2))
    cx.release(delta)
    zero = cx.binary('le', square, 0.)
    one = cx.binary('fill', square, 1.)
    safe = cx.select(zero, one, square)
    cx.release(one)
    cx.release(zero)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', square, square, inverse)
    cx.release(inverse)
    area = cx.binary('scale', cx.fields['radius'], 2 * pi)
    cx.issue('mul', area, area, square)
    cx.release(square)
    return area


def _columns(cx, source, width):
    tile = cx.temp(source.shape[0], width)
    for column in range(width):
        cx.issue('copy', tile.cols(column), source)
    return tile


def _integrate(cx, start, end, area):
    fields = cx.fields
    segments, zones = fields['visibility'].shape
    left = _conv.gather_static(cx, fields['temperature'], start)
    gradient = _conv.gather_static(cx, fields['temperature'], end)
    cx.issue('sub', gradient, gradient, left)
    coefficient = _columns(cx, area, zones)
    cx.issue('scale', coefficient, coefficient, 5.670374419e-8)
    cx.issue('mul', coefficient, coefficient, fields['emissivity'])
    cx.issue('mul', coefficient, coefficient, fields['visibility'])
    ambient = cx.binary('fill', coefficient, 1.)
    cx.issue('mul_rows', ambient, ambient, fields['radiation_temperature'])
    ambient_sq = cx.binary('mul', ambient, ambient)
    zone = cx.binary('fill', coefficient, 0.)
    endpoint = cx.temp(segments, 2)
    cx.issue('fill', endpoint, endpoint, 0.)
    offset = (3 / 5)**0.5 / 2
    for fraction, weight in ((0.5 - offset, 5 / 18), (0.5, 4 / 9), (0.5 + offset, 5 / 18)):
        point = cx.binary('scale', gradient, fraction)
        cx.issue('add', point, point, left)
        sample = _columns(cx, point, zones)
        difference = cx.binary('sub', ambient, sample)
        work = cx.binary('add', ambient, sample)
        cx.issue('mul', difference, difference, work)
        cx.issue('mul', sample, sample, sample)
        cx.issue('add', sample, sample, ambient_sq)
        cx.issue('mul', difference, difference, sample)
        cx.release(sample)
        cx.issue('scale', work, coefficient, weight)
        cx.issue('mul', work, work, difference)
        cx.release(difference)
        cx.issue('add', zone, zone, work)
        cx.issue('sum_cols', point, work)
        cx.release(work)
        for side, basis in enumerate((1 - fraction, fraction)):
            share = cx.binary('scale', point, basis)
            cx.issue('add', endpoint.cols(side), endpoint.cols(side), share)
            cx.release(share)
        cx.release(point)
    for tile in (left, gradient, coefficient, ambient, ambient_sq):
        cx.release(tile)
    return zone, endpoint


def emit(cx, edges):
    fields = cx.fields
    start, end = edges.T
    area = _area(cx, start, end)
    zone, endpoint = _integrate(cx, start, end, area)
    external = cx.binary('fill', fields['radiation_temperature'], 0.)
    for segment in range(len(edges)):
        cx.issue('add', external, external, zone.rows(segment, 1))
    duration = _columns(cx, fields['dt'], zone.shape[1])
    cx.issue('neg', duration, duration)
    cx.issue('mul', external, external, duration)
    cx.release(duration)
    heat = cx.binary('fill', fields['temperature'], 0.)
    for side, indices in enumerate((start, end)):
        shares = cx.binary('mul_rows', endpoint.cols(side), fields['dt'])
        _conv.scatter_add_static(cx, heat, indices, shares)
        cx.release(shares)
    held = cx.binary('le', fields['heat_capacity'], 0.)
    one = cx.binary('fill', heat, 1.)
    cx.issue('copy_if', held, one, fields['fixed'])
    boundary = cx.select(held, heat, 0.)
    safe = cx.select(held, one, fields['heat_capacity'])
    cx.release(one)
    updated = emit_div(cx, heat, safe)
    cx.release(safe)
    cx.issue('add', updated, fields['temperature'], updated)
    cx.issue('copy_if', updated, fields['temperature'], held)
    cx.release(held)
    fields.update(area=area, zone_power=zone, endpoint_power=endpoint, node_heat=heat,
                  external_heat=external, boundary_heat=boundary, temperature=updated)


def build(nnode, edges, nzone=1, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (segment, 2)')
    if any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    segments = len(edges)
    if not segments or nzone < 1:
        raise ValueError('expected positive segment and zone counts')
    cx = _conv.Context(G)
    sizes = ((nnode, 3), (segments, 1), (nnode, 1), (segments, nzone), (1, nzone), (segments, nzone),
             (nnode, 1), (1, 1), (nnode, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, edges)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, radius, temperature, emissivity, radiation_temperature, visibility, heat_capacity, dt, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, radius, temperature, emissivity, radiation_temperature, visibility,
                  heat_capacity, dt, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], (np.float32,) * 8 + (np.int32,))


def _pack(position, edges, radius, temperature, emissivity, radiation_temperature,
          visibility, heat_capacity, dt, fixed=False):
    if position.ndim != 3 or position.shape[-1] != 3 or temperature.shape != position.shape[:2]:
        raise ValueError('expected position (env, node, 3) and temperature (env, node)')
    if position.dtype != np.float32 or temperature.dtype != np.float32:
        raise TypeError('expected float32 states')
    if not np.isfinite(position).all():
        raise ValueError('expected finite positions')
    nodes = temperature.shape
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def field(value, shape):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('expected finite nonnegative inputs')
        return array

    envs = len(position)
    segments = (envs, len(edges))
    ambient = np.asarray(radiation_temperature, dtype=np.float32)
    if not ambient.ndim:
        ambient = ambient.reshape(1)
    zones = (*segments, ambient.shape[-1])
    ambient = field(ambient, (envs, zones[-1]))
    visibility = field(visibility, zones)
    if (visibility.sum(axis=-1) > 1).any():
        raise ValueError('visible fractions must sum to at most one')
    if np.ndim(emissivity) < 3:
        emissivity = field(emissivity, segments)[..., None]
    emissivity = field(emissivity, zones)
    if (emissivity > 1).any():
        raise ValueError('emissivity must not exceed one')
    outputs = (segments, zones, (*segments, 2), nodes, ambient.shape, nodes)
    return _Data(envs, position.dtype, position, field(radius, segments), field(temperature, nodes), emissivity,
                 ambient, visibility, field(heat_capacity, nodes), field(dt, (envs, 1)), fixed,
                 *(np.empty(shape, np.float32) for shape in outputs))


def run(position, edges, radius, temperature, emissivity, radiation_temperature,
        visibility, heat_capacity, dt, fixed=False):
    data = _pack(position, edges, radius, temperature, emissivity, radiation_temperature,
                 visibility, heat_capacity, dt, fixed)
    result = build(position.shape[1], edges, data.radiation_temperature.shape[1]).simulate(data)
    if not np.isfinite(result.temperature).all() or (result.temperature < 0).any():
        raise ValueError('invalid absolute temperature after radiation step')
    return CableRadiation(*(getattr(result, name) for name in BINDING.writes))
