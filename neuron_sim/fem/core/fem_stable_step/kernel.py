"""Runtime tetrahedral wave limits and bounded explicit substeps."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemStableStep(NamedTuple):
    length: np.ndarray
    wave_speed: np.ndarray
    element_dt: np.ndarray
    degenerate: np.ndarray
    invalid_material: np.ndarray
    stable_dt: np.ndarray
    limiting_element: np.ndarray
    substeps: np.ndarray
    substep_dt: np.ndarray
    actual_dt: np.ndarray
    no_active: np.ndarray
    insufficient_budget: np.ndarray
    safe: np.ndarray


BINDING = Binding('fem_stable_step', ('position', 'density', 'lame_lambda', 'lame_mu', 'active', 'dt',
                                      'max_substeps', 'safety'), FemStableStep._fields)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, src: ctx.binary('recip_exact', src), steps=0)


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    positive = cx.binary('greater', value, zero)
    finite = cx.binary('lt', value, float('inf'))
    cx.issue('mul', positive, positive, finite)
    _release(cx, zero, finite)
    return positive


def _sqrt(cx, squared):
    valid = _positive(cx, squared)
    operand = cx.select(valid, squared, 1.)
    inverse = emit_rsqrt(cx, operand, seed=lambda ctx, src: ctx.binary('rsqrt_exact', src), steps=0)
    cx.issue('mul', operand, operand, inverse)
    result = cx.select(valid, operand, 0.)
    _release(cx, valid, operand, inverse)
    return result


def _height(cx, position, tets):
    finite = cx.binary('mask_bits', position, 0x7f800000)
    cx.issue('lt', finite, finite, float('inf'))
    clean = cx.select(finite, position, 0.)
    node_ok = cx.temp(position.shape[0], 1)
    cx.issue('min_cols', node_ok, finite)
    cx.release(finite)
    origin = gather_static(cx, clean, tets[:, 0])
    geometry_ok = gather_static(cx, node_ok, tets[:, 0])
    edges = []
    for corner in (1, 2, 3):
        vertex_ok = gather_static(cx, node_ok, tets[:, corner])
        cx.issue('mul', geometry_ok, geometry_ok, vertex_ok)
        cx.release(vertex_ok)
        edge = gather_static(cx, clean, tets[:, corner])
        cx.issue('sub', edge, edge, origin)
        edges.append(edge)
    _release(cx, origin, clean, node_ok)
    first, second, third = edges
    side = cx.binary('sub', second, first)
    other = cx.binary('sub', third, first)
    for index, (left, right) in enumerate(((first, second), (second, third), (third, first), (side, other))):
        normal = emit_cross(cx, left, right)
        squared = emit_dot3(cx, normal, normal)
        if index == 0:
            volume = emit_dot3(cx, third, normal)
            cx.issue('mask_bits', volume, volume, 0x7fffffff)
            largest = squared
        else:
            larger = cx.binary('greater', squared, largest)
            cx.issue('copy_if', largest, squared, larger)
            _release(cx, larger, squared)
        cx.release(normal)
    _release(cx, *edges, side, other)
    area = _sqrt(cx, largest)
    valid = _positive(cx, area)
    cx.issue('mul', valid, valid, geometry_ok)
    cx.release(geometry_ok)
    denominator = cx.select(valid, area, 1.)
    height = _divide(cx, volume, denominator)
    result = cx.select(valid, height, 0.)
    _release(cx, largest, volume, area, valid, denominator, height)
    return result


def _speed(cx, density, lame_lambda, lame_mu):
    twice = cx.binary('scale', lame_mu, 2.)
    longitudinal = cx.binary('add', lame_lambda, twice)
    third = cx.binary('fill', twice, 3.)
    bulk = _divide(cx, twice, third)
    cx.issue('add', bulk, bulk, lame_lambda)
    valid = _positive(cx, density)
    for value in (lame_mu, bulk):
        positive = _positive(cx, value)
        cx.issue('mul', valid, valid, positive)
        cx.release(positive)
    denominator = cx.select(valid, density, 1.)
    squared = _divide(cx, longitudinal, denominator)
    speed = _sqrt(cx, squared)
    result = cx.select(valid, speed, 0.)
    _release(cx, twice, longitudinal, third, bulk, valid, denominator, squared, speed)
    return result


def _diagnostic(cx, value, active):
    valid = _positive(cx, value)
    cx.issue('mul', valid, valid, active)
    result = cx.select(valid, value, 0.)
    bad = cx.binary('sub', active, valid)
    cx.release(value)
    return result, bad, valid


def _minimum(cx, element_dt, active):
    """Inactive entries contribute infinity, blocked active entries contribute zero."""
    count = active.shape[0]
    candidates = cx.select(active, element_dt, float('inf'))
    packed = cx.temp(1, count)
    for index in range(count):
        cx.issue('copy', packed.cols(index), candidates.rows(index, 1))
    minimum = cx.temp(1, 1)
    cx.issue('min_cols', minimum, packed)
    ready = _positive(cx, minimum)
    stable = cx.select(ready, minimum, 0.)
    no_active = cx.binary('ge', minimum, float('inf'))
    winner = cx.binary('fill', minimum, -1.)
    for index in reversed(range(count)):
        larger = cx.binary('greater', packed.cols(index), minimum)
        current = cx.select(larger, winner, float(index))
        _release(cx, winner, larger)
        winner = current
    limiting = cx.select(ready, winner, -1.)
    _release(cx, candidates, packed, minimum, winner)
    return stable, limiting, no_active, ready


def _budget(cx, stable, ready, dt, max_substeps):
    requested = cx.select(ready, dt, 0.)
    divisor = cx.select(ready, stable, 1.)
    ratio = _divide(cx, requested, divisor)
    budget = cx.binary('copy', max_substeps)
    above = cx.binary('greater', ratio, budget)
    cx.issue('copy_if', ratio, budget, above)
    integer = cx.temp(1, 1, nl.int32)
    cx.issue('copy', integer, ratio)
    count = cx.binary('copy', integer)
    round_up = cx.binary('greater', ratio, count)
    cx.issue('add', count, count, round_up)
    _release(cx, divisor, ratio, above, integer, round_up)
    capacity = cx.binary('mul', count, stable)
    short = cx.binary('greater', requested, capacity)
    spare = cx.binary('greater', budget, count)
    extra = cx.binary('mul', short, spare)
    insufficient = cx.binary('sub', short, extra)
    cx.issue('add', count, count, extra)
    actual = cx.select(insufficient, capacity, requested)
    moving = _positive(cx, count)
    denominator = cx.select(moving, count, 1.)
    step = _divide(cx, actual, denominator)
    excessive = cx.binary('greater', step, stable)
    cx.issue('copy_if', step, stable, excessive)
    cx.issue('copy_if', step, stable, insufficient)
    safe = cx.binary('sub', ready, insufficient)
    _release(cx, requested, budget, capacity, short, spare, extra, moving, denominator, excessive)
    return count, step, actual, insufficient, safe


def emit(cx, tets, position, density, lame_lambda, lame_mu, active, dt, max_substeps, safety):
    enabled = cx.binary('copy', active)
    height, degenerate, geometry_ok = _diagnostic(cx, _height(cx, position, tets), enabled)
    speed, invalid, material_ok = _diagnostic(cx, _speed(cx, density, lame_lambda, lame_mu), enabled)
    numerator = cx.binary('mul_rows', height, safety)
    denominator = cx.select(material_ok, speed, 1.)
    transit = _divide(cx, numerator, denominator)
    candidate = cx.select(material_ok, transit, 0.)
    _release(cx, numerator, denominator, transit, geometry_ok, material_ok)
    stable, limiting, empty, ready = _minimum(cx, candidate, enabled)
    count, step, actual, short, safe = _budget(cx, stable, ready, dt, max_substeps)
    _release(cx, ready, enabled)
    outputs = [height, speed, candidate, degenerate, invalid, stable, limiting, count, step, actual, empty, short, safe]
    for index in (3, 4, 6, 7, 10, 11, 12):
        value = outputs[index]
        outputs[index] = cx.temp(*value.shape, nl.int32)
        cx.issue('copy', outputs[index], value)
        cx.release(value)
    return tuple(outputs)


@dataclass(kw_only=True)
class StableStepKernel(Kernel):
    elements: int
    nodes: int

    def run(self, position, density, lame_lambda, lame_mu, active, dt, max_substeps, safety=1., *, launch=None):
        envs = len(position)
        if position.shape != (envs, self.nodes, 3):
            raise ValueError('expected position (env, node, 3)')
        if position.dtype != np.float32:
            raise TypeError('expected float32 positions')
        if (isinstance(max_substeps, bool) or not isinstance(max_substeps, (int, np.integer))
                or not 1 <= max_substeps <= 2**24):
            raise ValueError('expected integer budget in [1, 2**24]')
        dt = np.broadcast_to(np.asarray(dt, np.float32), (envs,))
        safety = np.asarray(safety, np.float32)
        if safety.ndim or not 0 < safety <= 1 or not (np.isfinite(dt) & (dt >= 0)).all():
            raise ValueError('expected safety in (0, 1] and finite nonnegative dt')
        shape = (envs, self.elements)
        active = np.broadcast_to(active, shape)
        if active.dtype != np.bool_:
            raise TypeError('expected boolean active mask')
        materials = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in (density, lame_lambda, lame_mu)]
        if not self.elements:
            active = np.zeros((envs, 1), bool)
            materials = [np.ones((envs, 1), np.float32)] * 3
        if not self.nodes:
            position = np.zeros((envs, 1, 3), np.float32)
        budget = np.broadcast_to(max_substeps, (envs,))
        data = SimpleNamespace(nenv=envs, position=position, density=materials[0], lame_lambda=materials[1],
                               lame_mu=materials[2], active=active, dt=dt, max_substeps=budget,
                               safety=np.broadcast_to(safety, (envs,)))
        types = (np.float32,) * 3 + (bool, bool, np.float32, np.int64, np.int64, np.float32, np.float32,
                                    bool, bool, bool)
        result = FemStableStep(*(np.empty(shape if index < 5 else (envs,), dtype)
                                 for index, dtype in enumerate(types)))
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for dest, tile in zip(result, (launch or self.simulate_batch)(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                if chunk.size:
                    chunk[:] = tile.reshape(width, *dest.shape[1:])[:len(chunk)]
        usable = active[:, :self.elements] & ~result.degenerate & ~result.invalid_material
        if (usable & ((result.element_dt <= 0) | ~np.isfinite(result.element_dt))).any():
            raise FloatingPointError('unrepresentable element step')
        return result


def build(tets, nnode, G=1):
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if (tets < 0).any() or (tets >= nnode).any():
        raise IndexError('tetrahedron node index out of bounds')
    cx = Context(G)
    count = max(1, len(tets))
    inputs = (cx.temp(max(1, nnode), 3), *(cx.temp(count, 1) for _ in range(3)), cx.temp(count, 1, nl.int32),
              cx.temp(1, 1), cx.temp(1, 1, nl.int32), cx.temp(1, 1))
    connectivity = tets if len(tets) else np.zeros((1, 4), np.int32)
    outputs = tuple(tile.slot for tile in emit(cx, connectivity, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, density, lame_lambda, lame_mu, active, dt, max_substeps, safety):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((position, density, lame_lambda, lame_mu, active, dt, max_substeps, safety)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    types = (np.float32,) * 4 + (np.int32, np.float32, np.int32, np.float32)
    return StableStepKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:len(inputs)], types, elements=len(tets), nodes=nnode)


def fem_stable_step(position, tets, density, lame_lambda, lame_mu, active, dt, max_substeps, safety=1., *, G=1):
    return build(tets, position.shape[1], G).run(position, density, lame_lambda, lame_mu, active, dt,
                                                 max_substeps, safety)
