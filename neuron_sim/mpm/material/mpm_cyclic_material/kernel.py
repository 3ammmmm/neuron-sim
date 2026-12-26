"""Directional cyclic MPM material, with a device-owned reversal history."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.mpm.material.mpm_stress_scatter.kernel import _masked_columns, execute_ops
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class CyclicHistory(NamedTuple):
    previous: np.ndarray
    direction: np.ndarray
    reversal: np.ndarray
    last_amplitude: np.ndarray
    sum_squared: np.ndarray
    damage: np.ndarray


class CyclicResult(NamedTuple):
    load: np.ndarray
    turning: np.ndarray
    amplitude: np.ndarray
    history: CyclicHistory
    stiffness: np.ndarray
    piola: np.ndarray
    tau: np.ndarray
    slot_force: np.ndarray
    grid_force: np.ndarray
    valid: np.ndarray


HISTORY = CyclicHistory._fields
BINDING = Binding('mpm_cyclic_material', (
    'deformation_gradient', 'reference_direction', 'reference_volume', 'modulus', 'rate', 'node_index',
    'weight_gradient', 'particle_valid', 'neighbor_valid', 'residual', *HISTORY), (
    'load', 'turning', 'amplitude', *HISTORY, 'stiffness', 'piola', 'tau', 'slot_force', 'grid_force', 'valid'))
CyclicData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


@dataclass(frozen=True)
class Grid:
    nparticle: int
    nneighbor: int
    nnode: int
    _cache: dict = field(default_factory=dict, compare=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def _require(cx, valid, condition):
    cx.issue('mul', valid, valid, condition)
    cx.release(condition)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _finite(cx, valid, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    finite = cx.binary('le', magnitude, float(np.finfo(np.float32).max))
    cx.release(magnitude)
    if value.shape[1] > 1:
        reduced = cx.temp(value.shape[0], 1)
        cx.issue('min_cols', reduced, finite)
        cx.release(finite)
        finite = reduced
    _require(cx, valid, finite)


def _sample(cx, direction):
    fields = cx.fields
    matrix, axis = fields['deformation_gradient'], fields['reference_direction']
    valid = cx.binary('copy', fields['particle_valid'])
    for name in ('reference_volume', 'modulus', 'rate', 'previous', 'reversal', 'last_amplitude', 'sum_squared'):
        _finite(cx, valid, fields[name])
    for name in ('modulus', 'rate', 'last_amplitude', 'sum_squared', 'residual', 'damage'):
        _require(cx, valid, cx.binary('ge', fields[name], 0.))
    for name in ('residual', 'damage'):
        _require(cx, valid, cx.binary('le', fields[name], 1.))
    _require(cx, valid, cx.binary('ge', direction, -1.))
    _require(cx, valid, cx.binary('le', direction, 1.))
    for slot in range(fields['node_index'].shape[1]):
        gradient = _masked_columns(cx, fields['weight_gradient'].cols(3 * slot, 3),
                                   fields['neighbor_valid'].cols(slot))
        _finite(cx, valid, gradient)
        cx.release(gradient)
    area = _math.emit_cross(cx, matrix.cols(3, 3), matrix.cols(6, 3))
    determinant = _math.emit_dot3(cx, matrix.cols(0, 3), area)
    cx.release(area)
    norm = _math.emit_dot3(cx, axis, axis)
    mapped = _math.emit_mat_vec(cx, matrix, axis)
    length = _math.emit_dot3(cx, mapped, mapped)
    zero = cx.binary('fill', norm, 0.)
    for value in (determinant, norm, fields['reference_volume']):
        _require(cx, valid, cx.binary('greater', value, zero))
    cx.release(zero)
    for value in (determinant, norm, length):
        _finite(cx, valid, value)
    safe = cx.select(valid, norm, 1.)
    ratio = _divide(cx, length, safe)
    difference = cx.binary('sub', length, norm)
    nonzero = cx.binary('mask_bits', difference, 0x7fffffff)
    sample = cx.select(nonzero, ratio, 1.)
    cx.issue('offset', sample, sample, -1.)
    cx.issue('scale', sample, sample, .5)
    _finite(cx, valid, sample)
    _math._release(cx, determinant, norm, length, ratio, difference, nonzero)
    return valid, sample, mapped, safe


def _stress(cx, valid, sample, mapped, norm, damage):
    fields = cx.fields
    remaining = cx.binary('offset', fields['residual'], -1.)
    cx.issue('mul', remaining, remaining, damage)
    cx.issue('offset', remaining, remaining, 1.)
    stiffness = cx.binary('mul', fields['modulus'], remaining)
    numerator = cx.binary('mul', stiffness, sample)
    scale = _divide(cx, numerator, norm)
    _math._release(cx, remaining, numerator)
    first = cx.temp(mapped.shape[0], 9)
    for row in range(3):
        factor = cx.binary('mul', scale, mapped.cols(row))
        for col in range(3):
            cx.issue('mul', first.cols(3 * row + col), factor, fields['reference_direction'].cols(col))
        cx.release(factor)
    cx.release(scale)
    transpose = _math.emit_mat_t(cx, fields['deformation_gradient'])
    spatial = _math.emit_mat_mat(cx, first, transpose)
    cx.release(transpose)
    for tensor in (first, spatial):
        _finite(cx, valid, tensor)
    for name, source in (('piola', first), ('tau', spatial), ('stiffness', stiffness), ('load', sample)):
        target = fields[name]
        cx.issue('fill', target, target, 0.)
        for col in range(target.shape[1]):
            cx.issue('copy_if', target.cols(col), source.cols(col), valid)
    _math._release(cx, first, spatial, stiffness)


def _advance(cx):
    fields = cx.fields
    previous, direction, reversal, last, total, damage = (fields[name] for name in HISTORY)
    old = cx.binary('copy', direction)
    valid, sample, mapped, norm = _sample(cx, old)
    rising = cx.binary('greater', sample, previous)
    falling = cx.binary('greater', previous, sample)
    motion = cx.binary('sub', rising, falling)
    moved = cx.binary('add', rising, falling)
    product = cx.binary('mul', motion, old)
    turn = cx.binary('lt', product, 0.)
    _math._release(cx, rising, falling, product)
    delta = cx.binary('sub', previous, reversal)
    magnitude = cx.binary('mask_bits', delta, 0x7fffffff)
    amplitude = cx.select(turn, magnitude, 0.)
    squared = cx.binary('mul', amplitude, amplitude)
    accumulated = cx.binary('add', total, squared)
    _finite(cx, valid, accumulated)
    increment = cx.binary('mul', fields['rate'], squared)
    candidate = cx.binary('add', damage, increment)
    below = cx.binary('le', candidate, 1.)
    updated = cx.select(below, candidate, 1.)
    _math._release(cx, delta, magnitude, squared, increment, candidate, below)
    _stress(cx, valid, sample, mapped, norm, updated)
    _math._release(cx, mapped, norm)
    cx.issue('mul', turn, turn, valid)
    cx.issue('mul', moved, moved, valid)
    cx.issue('copy', fields['valid'], valid)
    cx.issue('copy', fields['turning'], turn)
    cx.issue('fill', fields['amplitude'], fields['amplitude'], 0.)
    cx.issue('copy_if', fields['amplitude'], amplitude, turn)
    cx.issue('copy_if', reversal, previous, turn)
    cx.issue('copy_if', last, amplitude, turn)
    cx.issue('copy_if', old, motion, moved)
    cx.issue('copy', direction, old)
    for target, value in ((previous, sample), (total, accumulated), (damage, updated)):
        cx.issue('copy_if', target, value, valid)
    _math._release(cx, old, motion, moved, turn, amplitude, sample, accumulated, updated)
    return valid


def _scatter(cx, valid):
    fields = cx.fields
    nodes, grid = fields['node_index'], fields['grid_force']
    volume = cx.binary('neg', fields['reference_volume'])
    components = [cx.temp(*nodes.shape) for _ in range(3)]
    for slot in range(nodes.shape[1]):
        gradient = fields['weight_gradient'].cols(3 * slot, 3)
        enabled = cx.select(fields['neighbor_valid'].cols(slot), valid, 0.)
        bits = cx.binary('mask_bits', gradient, 0x7fffffff)
        active = cx.binary('fill', valid, 0.)
        product = _math.emit_mat_vec(cx, fields['tau'], gradient)
        for axis in range(3):
            cx.issue('copy_if', active, enabled, bits.cols(axis))
        for axis, component in enumerate(components):
            value = product.cols(axis)
            cx.issue('mul', value, value, volume)
            masked = cx.select(active, value, 0.)
            cx.issue('copy', fields['slot_force'].cols(3 * slot + axis), masked)
            cx.issue('copy', component.cols(slot), masked)
            cx.release(masked)
        _math._release(cx, enabled, bits, active, product)
    cx.release(volume)
    other = cx.temp(*nodes.shape, nl.int32)
    zero = cx.binary('fill', components[0], 0.)
    for node in range(grid.shape[0]):
        cx.ops.append(('xor_node', other.ref(), nodes.ref(), node))
        cx.instructions['Vector'] += 1
        for axis, component in enumerate(components):
            selected = cx.select(other, zero, component)
            target = grid.rows(node, 1).cols(axis)
            cx.ops.append(('sum_slots', target.ref(), selected.ref(), None))
            cx.instructions['Vector'] += 1
            cx.release(selected)
    _math._release(cx, other, zero, *components)


def emit(cx, model=None, constants=()):
    valid = _advance(cx)
    _scatter(cx, valid)
    cx.release(valid)


def build(m, G=1):
    count, width = m.nparticle, m.nneighbor
    if min(count, width, m.nnode) < 1:
        raise ValueError('physical capacities must be positive')
    cx = _conv.Context(G)
    widths = dict(deformation_gradient=9, reference_direction=3, node_index=width, weight_gradient=3 * width,
                  neighbor_valid=width, piola=9, tau=9, slot_force=3 * width)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        integer = name in ('node_index', 'particle_valid', 'neighbor_valid', 'direction', 'turning', 'valid')
        tail = (m.nnode, 3) if name == 'grid_force' else (count, widths.get(name, 1))
        cx.fields[name] = cx.temp(*tail, nl.int32 if integer else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    nread = len(BINDING.reads)
    cx.instructions['DMA'] += nread + len(destinations)

    @nki.jit
    def kernel(deformation_gradient, reference_direction, reference_volume, modulus, rate, node_index,
               weight_gradient, particle_valid, neighbor_valid, residual, previous, direction, reversal,
               last_amplitude, sum_squared, damage):
        sources = (deformation_gradient, reference_direction, reference_volume, modulus, rate, node_index,
                   weight_gradient, particle_valid, neighbor_valid, residual, previous, direction, reversal,
                   last_amplitude, sum_squared, damage)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in destinations:
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            outputs.append(output)
        return tuple(outputs)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:nread])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:nread], types)


def prepare(deformation_gradient, reference_direction, reference_volume, modulus, rate, node_index,
            weight_gradient, particle_valid, neighbor_valid, nnode, history=None, *, residual=0):
    """Broadcast cyclic-material inputs and allocate host output shapes without classifying samples."""
    if deformation_gradient.dtype != np.float32:
        raise TypeError('expected float32 deformation_gradient')
    nenv, count = shape = particle_valid.shape
    width = node_index.shape[-1]
    if (deformation_gradient.shape != (*shape, 3, 3) or node_index.shape != (*shape, width)
            or neighbor_valid.shape != node_index.shape or weight_gradient.shape != (*node_index.shape, 3)):
        raise ValueError('inconsistent particle or stencil shape')
    if history is None:
        zero = np.zeros(shape, np.float32)
        history = CyclicHistory(zero, np.zeros(shape, np.int8), zero, zero, zero, zero)
    if any(value.shape != shape for value in history):
        raise ValueError('inconsistent history shape')
    axis = np.broadcast_to(np.asarray(reference_direction, np.float32), (*shape, 3))
    volume, base, rate, residual = (np.broadcast_to(np.asarray(value, np.float32), shape)
                                    for value in (reference_volume, modulus, rate, residual))
    if not width:
        width = 1
        node_index = np.zeros((*shape, width), np.int32)
        neighbor_valid = np.zeros(node_index.shape, bool)
        weight_gradient = np.zeros((*node_index.shape, 3), np.float32)
    real = np.empty(shape, np.float32)
    data = CyclicData(nenv, np.float32, deformation_gradient, axis, volume, base, rate, node_index,
                      np.asarray(weight_gradient, np.float32), particle_valid, neighbor_valid, residual, *history,
                      real, np.empty(shape, bool), real, real, np.empty_like(deformation_gradient),
                      np.empty_like(deformation_gradient), np.empty(weight_gradient.shape, np.float32),
                      np.empty((nenv, nnode, 3), np.float32), np.empty(shape, bool))
    return Grid(count, width, nnode), data


def result(data, width):
    outside = (data.node_index < 0) | (data.node_index >= data.grid_force.shape[1])
    if data.weight_gradient[outside & data.neighbor_valid & data.valid[..., None]].any():
        raise IndexError('active node index outside grid')
    history = CyclicHistory(*(getattr(data, name) for name in HISTORY))
    return CyclicResult(data.load, data.turning, data.amplitude, history, data.stiffness, data.piola,
                        data.tau, data.slot_force[:, :, :width], data.grid_force, data.valid)


def run(deformation_gradient, reference_direction, reference_volume, modulus, rate, node_index,
        weight_gradient, particle_valid, neighbor_valid, nnode, history=None, *, residual=0):
    model, data = prepare(deformation_gradient, reference_direction, reference_volume, modulus, rate, node_index,
                          weight_gradient, particle_valid, neighbor_valid, nnode, history, residual=residual)
    output, _ = _conv.run_segment(model, data, BINDING.segment)
    return result(output, node_index.shape[-1])
