"""Resident two-sided cloth seam heat exchange on static material edges."""

from math import factorial
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding


class ClothSeamHeat(NamedTuple):
    point_temperature: np.ndarray
    point_power: np.ndarray
    point_heat: np.ndarray
    node_heat: np.ndarray
    temperature: np.ndarray


BINDING = Binding('cloth_seam_heat', ('temperature', 'heat_capacity', 'length', 'resistance', 'dt', 'active', 'failed'),
                  ClothSeamHeat._fields)


def _conductance(cx, length, resistance, active, failed):
    enabled = cx.binary('lt', failed, 0.5)
    cx.issue('mul', enabled, enabled, active)
    safe = cx.select(enabled, resistance, 1.)
    value = cx.select(enabled, length, 0.)
    cx.release(enabled)
    inverse = emit_recip(cx, safe)
    cx.issue('mul', value, value, inverse)
    cx.release(safe)
    cx.release(inverse)
    return value


def _duration(cx, rate, dt):
    """Evaluate (1-exp(-x))/rate, using dt times its regular series for x < 1."""
    argument = cx.binary('mul_rows', rate, dt)
    small = cx.binary('lt', argument, 1.)
    cx.issue('neg', argument, argument)
    decay = emit_exp(cx, argument)
    positive = cx.binary('fill', rate, 0.)
    cx.issue('greater', positive, rate, positive)
    inverse = emit_recip_or(cx, rate, positive, 0.)
    cx.issue('neg', decay, decay)
    cx.issue('offset', decay, decay, 1.)
    cx.issue('mul', decay, decay, inverse)
    cx.release(inverse)
    bounded = cx.select(small, argument, 0.)
    cx.release(argument)
    series = cx.binary('fill', bounded, 1. / factorial(11))
    for degree in range(10, 0, -1):
        cx.issue('mul', series, series, bounded)
        cx.issue('offset', series, series, 1. / factorial(degree))
    cx.release(bounded)
    cx.issue('mul_rows', series, series, dt)
    cx.issue('mul', small, small, positive)
    cx.issue('copy_if', decay, series, small)
    for tile in (positive, series, small):
        cx.release(tile)
    return decay


def _assemble(cx, topology, values, nodes):
    result = cx.temp(nodes, 1)
    cx.issue('fill', result, result, 0.)
    piece = cx.temp(1, 1)
    for seam, sides in enumerate(topology):
        for side, endpoints in enumerate(sides):
            source = values.rows(seam, 1).cols(side if values.shape[1] == 2 else 0)
            for node, weight in endpoints:
                target = result.rows(node, 1)
                cx.issue('scale', piece, source, weight)
                cx.issue('add', target, target, piece)
    cx.release(piece)
    return result


def emit(cx, topology, temperature, heat_capacity, length, resistance, dt, active, failed):
    """Borrow input tiles; topology lists nonzero (node, weight) pairs per side."""
    nodes, seams = temperature.shape[0], len(topology)
    conductance = _conductance(cx, length, resistance, active, failed)
    rates = _assemble(cx, topology, conductance, nodes)
    inverse = emit_recip(cx, heat_capacity)
    cx.issue('mul', rates, rates, inverse)
    points = cx.temp(seams, 2)
    limits = cx.temp(seams, 2)
    for seam, sides in enumerate(topology):
        for side, endpoints in enumerate(sides):
            point = points.rows(seam, 1).cols(side)
            limit = limits.rows(seam, 1).cols(side)
            first = endpoints[0][0]
            start = temperature.rows(first, 1)
            cx.issue('copy', limit, rates.rows(first, 1))
            if len(endpoints) == 1:
                cx.issue('copy', point, start)
            else:
                last, fraction = endpoints[1]
                cx.issue('sub', point, temperature.rows(last, 1), start)
                cx.issue('scale', point, point, fraction)
                cx.issue('add', point, start, point)
                other = rates.rows(last, 1)
                larger = cx.binary('greater', other, limit)
                cx.issue('copy_if', limit, other, larger)
                cx.release(larger)
    cx.release(rates)
    rate = cx.binary('add', limits.cols(0), limits.cols(1))
    cx.release(limits)
    duration = _duration(cx, rate, dt)
    cx.release(rate)
    power = cx.temp(seams, 2)
    heat = cx.temp(seams, 2)
    cx.issue('sub', power.cols(0), points.cols(1), points.cols(0))
    cx.issue('mul', power.cols(0), power.cols(0), conductance)
    cx.issue('neg', power.cols(1), power.cols(0))
    cx.issue('mul', heat.cols(0), power.cols(0), duration)
    cx.issue('neg', heat.cols(1), heat.cols(0))
    cx.release(duration)
    cx.release(conductance)
    node_heat = _assemble(cx, topology, heat, nodes)
    updated = cx.binary('mul', node_heat, inverse)
    cx.issue('add', updated, temperature, updated)
    cx.release(inverse)
    return points, power, heat, node_heat, updated


def _topology(nodes, edges, coordinate):
    edges = np.asarray(edges)
    if edges.ndim != 3 or edges.shape[1:] != (2, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edge pairs (seam, 2, 2)')
    if (edges < 0).any() or (edges >= nodes).any():
        raise IndexError('cloth node index out of bounds')
    fraction = np.broadcast_to(np.asarray(coordinate, np.float32), edges.shape[:2])
    if not ((fraction >= 0) & (fraction <= 1)).all():
        raise ValueError('material coordinates must lie in [0, 1]')

    def side(pair, position):
        weights = (np.float32(1) - position, position)
        return tuple((int(node), float(weight)) for node, weight in zip(pair, weights, strict=True) if weight)

    return tuple((side(pair[0], coords[0]), side(pair[1], coords[1]))
                 for pair, coords in zip(edges, fraction, strict=True))


def build(m=None, G=1, *, nodes, edges, coordinate):
    topology = _topology(nodes, edges, coordinate)
    if m is not None:
        return m.cache((__name__, G, nodes, topology), lambda: _build(G, nodes, topology))
    return _build(G, nodes, topology)


def _build(group, nodes, topology):
    cx = Context(group)
    seams = len(topology)
    inputs = [cx.temp(rows, 1) for rows in (nodes, nodes, seams, seams, 1, seams, seams)]
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(temperature, heat_capacity, length, resistance, dt, active, failed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((temperature, heat_capacity, length, resistance, dt, active, failed)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            outputs.append(result)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_seam_heat(temperature, heat_capacity, edges, coordinate, length, resistance, dt,
                    active=True, failed=False, *, G=1):
    """Simulate batched float32 temperatures; only geometry is specialized at build time."""
    temperature = np.asarray(temperature)
    if temperature.dtype != np.float32:
        raise TypeError('expected float32 temperature')
    if temperature.ndim != 2 or not np.isfinite(temperature).all():
        raise ValueError('expected finite temperature (env, node)')
    nenv, nodes = temperature.shape
    topology = _topology(nodes, edges, coordinate)
    shape = (nenv, len(topology))

    def field(value, size):
        return np.broadcast_to(np.asarray(value, np.float32), size)

    capacity = field(heat_capacity, temperature.shape)
    step = field(dt, (nenv,))
    if not (np.isfinite(capacity) & (capacity > 0)).all() or not (np.isfinite(step) & (step >= 0)).all():
        raise ValueError('expected finite positive capacity and finite nonnegative dt')
    active, failed = np.broadcast_to(active, shape), np.broadcast_to(failed, shape)
    if active.dtype != np.bool_ or failed.dtype != np.bool_:
        raise TypeError('expected boolean connection masks')
    length, resistance = field(length, shape), field(resistance, shape)
    invalid = ~np.isfinite(length) | (length < 0) | ~(resistance > 0)
    if (active & ~failed & invalid).any():
        raise ValueError('expected finite nonnegative length and positive resistance')
    if not nenv or not topology:
        return ClothSeamHeat(*(np.empty((*shape, 2), np.float32) for _ in range(3)),
                             np.zeros_like(temperature), temperature.copy())
    data = SimpleNamespace(nenv=nenv, temperature=temperature, heat_capacity=capacity, length=length,
                           resistance=resistance, dt=step, active=active, failed=failed)
    program = _build(G, nodes, topology)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    tails = [(len(topology), 2)] * 3 + [(nodes,)] * 2
    columns = zip(*batches, strict=True)
    return ClothSeamHeat(*(np.concatenate(parts).reshape(-1, *tail)[:nenv]
                           for parts, tail in zip(columns, tails, strict=True)))
