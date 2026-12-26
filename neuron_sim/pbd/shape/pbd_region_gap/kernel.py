"""Resident signed gap projection for dynamic pairs of weighted regions."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    regions: int
    iterations: int


class RegionGap(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    gap: np.ndarray
    gradient: np.ndarray
    multiplier: np.ndarray
    support_reaction: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_region_gap',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'weights',
                   'direction', 'lower', 'upper', 'compliance', 'valid'), RegionGap._fields)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _masked_copy(cx, dst, src, mask):
    for axis in range(3):
        cx.issue('copy_if', dst.cols(axis), src.cols(axis), mask)


def _sum_rows(cx, dst, values):
    cx.issue('copy', dst, values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', dst, dst, values.rows(index, 1))


def _dot(cx, dst, left, right, mass=None):
    products = cx.binary('mul', left, right)
    terms = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', terms, products)
    if mass is not None:
        cx.issue('mul', terms, terms, mass)
    _sum_rows(cx, dst, terms)
    _release(cx, terms, products)


def _difference(cx, first, second, totals, inverse, index):
    """Preserve proportional cancellation before rounding two independent reciprocals."""
    left = cx.binary('mul_rows', first, totals.rows(index + 1, 1))
    right = cx.binary('mul_rows', second, totals.rows(index, 1))
    cx.issue('sub', right, right, left)
    cx.issue('abs', right, right)
    equal = cx.binary('le', right, 0.)
    zeros = cx.binary('fill', first, 0.)
    positive = cx.binary('greater', left, zeros)
    cx.issue('mul', equal, equal, positive)
    cx.issue('mul_rows', first, first, inverse.rows(index, 1))
    cx.issue('mul_rows', second, second, inverse.rows(index + 1, 1))
    cx.issue('sub', second, second, first)
    cx.issue('copy_if', second, zeros, equal)
    _release(cx, left, right, positive, zeros, equal)


def _gradients(cx, model, mass, gradients):
    fields = cx.fields
    particles, regions, _ = model
    weights = cx.temp(2 * regions * particles, 1)
    totals = cx.temp(2 * regions, 1)
    groups = [weights.rows(index * particles, particles) for index in range(2 * regions)]
    cx.issue('fill', weights, weights, 0.)
    for index, group in enumerate(groups):
        source = fields['weights'].rows(index * particles, particles)
        cx.issue('copy_if', group, source, fields['valid'])
        _sum_rows(cx, totals.rows(index, 1), group)
    empty = cx.binary('le', totals, 0.)
    ones = cx.binary('fill', totals, 1.)
    cx.issue('copy_if', totals, ones, empty)
    inverse = _inverse(cx, totals)
    cx.release(ones)
    response = cx.temp(regions, 1)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    for row, gradient in enumerate(gradients):
        index = 2 * row
        first, second = groups[index:index + 2]
        _difference(cx, first, second, totals, inverse, index)
        absent = cx.binary('add', empty.rows(2 * row, 1), empty.rows(2 * row + 1, 1))
        direction = cx.binary('copy', fields['direction'].rows(row, 1))
        for axis in range(3):
            cx.issue('copy_if', direction.cols(axis), zero, absent)
            cx.issue('mul_rows', gradient.cols(axis), second, direction.cols(axis))
        _release(cx, direction, absent)
        _dot(cx, response.rows(row, 1), gradient, gradient, mass)
    _release(cx, weights, zero, empty, totals, inverse)
    return response


def _combine(cx, gradients, factors):
    total = cx.temp(*gradients[0].shape)
    term = cx.temp(*total.shape)
    for row, gradient in enumerate(gradients):
        for axis in range(3):
            cx.issue('mul_rows', term.cols(axis), gradient.cols(axis), factors.rows(row, 1))
        if row == 0:
            cx.issue('copy', total, term)
        else:
            cx.issue('add', total, total, term)
    cx.release(term)
    return total


def _project(cx, model, mass, gradients, inverse_square):
    fields = cx.fields
    position, gap, multiplier = fields['position'], fields['gap'], fields['multiplier']
    response = _gradients(cx, model, mass, gradients)
    inactive = fields['no_response']
    cx.issue('le', inactive, response, 0.)
    divisor = cx.binary('mul_rows', fields['compliance'], inverse_square.cols(0))
    cx.issue('add', divisor, divisor, response)
    ones = cx.binary('fill', divisor, 1.)
    cx.issue('copy_if', divisor, ones, inactive)
    inverse = _inverse(cx, divisor)
    _release(cx, divisor, ones)
    zero = cx.binary('fill', multiplier, 0.)
    cx.issue('copy', multiplier, zero)
    for step in range(model.iterations + 1):
        for row, gradient in enumerate(gradients):
            _dot(cx, gap.rows(row, 1), gradient, position)
        if step == model.iterations:
            break
        free = cx.binary('mul', response, multiplier)
        cx.issue('sub', free, gap, free)
        below = cx.binary('greater', fields['lower'], free)
        above = cx.binary('greater', free, fields['upper'])
        updated = cx.select(below, fields['lower'], free)
        cx.issue('copy_if', updated, fields['upper'], above)
        cx.issue('sub', updated, updated, free)
        cx.issue('mul', updated, updated, inverse)
        cx.issue('copy_if', updated, zero, inactive)
        _release(cx, free, below, above)
        delta = cx.binary('sub', updated, multiplier)
        cx.issue('copy', multiplier, updated)
        cx.release(updated)
        summed = _combine(cx, gradients, delta)
        correction = _scale(cx, mass, summed)
        candidate = cx.binary('add', position, correction)
        magnitude = cx.binary('abs', correction)
        cx.issue('copy_if', position, candidate, magnitude)
        cx.release(magnitude)
        _release(cx, delta, summed, correction, candidate)
    _release(cx, zero, inverse, response)


def emit(cx, model, constants):
    fields = cx.fields
    step, valid = fields['timestep'], fields['valid']
    mass = cx.select(valid, fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    fixed = cx.temp(model.particles, 1, nl.int32)
    stationary = cx.binary('le', mass, 0.)
    cx.issue('fill', fixed, fixed, 0)
    cx.issue('copy_if', fixed, valid, stationary)
    cx.release(stationary)
    cx.release(zero)
    predicted, position = fields['predicted_position'], fields['position']
    speed = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', speed, fields['initial_velocity'], speed)
    cx.issue('mul_rows', speed, speed, step)
    cx.issue('add', speed, fields['initial_position'], speed)
    cx.issue('fill', predicted, predicted, 0.)
    _masked_copy(cx, predicted, fields['initial_position'], fixed)
    _masked_copy(cx, predicted, speed, dynamic)
    cx.release(speed)
    cx.issue('copy', position, predicted)
    square = cx.binary('mul', step, step)
    inverse_square = _inverse(cx, square)
    cx.release(square)
    gradients = [fields['gradient'].rows(row * model.particles, model.particles) for row in range(model.regions)]
    _project(cx, model, mass, gradients, inverse_square)
    force = _combine(cx, gradients, fields['multiplier'])
    cx.issue('neg', force, force)
    cx.issue('mul_rows', force, force, inverse_square)
    reaction = fields['support_reaction']
    cx.issue('fill', reaction, reaction, 0.)
    _masked_copy(cx, reaction, force, fixed)
    _release(cx, force, inverse_square, fixed, mass)
    inverse = _inverse(cx, step)
    displacement = cx.binary('sub', position, fields['initial_position'])
    cx.issue('mul_rows', displacement, displacement, inverse)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    _masked_copy(cx, velocity, displacement, dynamic)
    _release(cx, inverse, displacement, dynamic)


def build(m, G=1):
    cx = conv.Context(G)
    vector, scalar = (m.particles, 3), (m.regions, 1)
    inputs = ((1, 3), vector, vector, vector, (m.particles, 1), (2 * m.regions * m.particles, 1),
              (m.regions, 3), scalar, scalar, scalar, (m.particles, 1))
    outputs = (vector, vector, vector, scalar, (m.regions * m.particles, 3), scalar, vector, scalar)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('valid', 'no_response') else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def region_kernel(timestep, position, velocity, acceleration, inv_mass, weights, direction, lower, upper,
                      compliance, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, weights, direction,
                                       lower, upper, compliance, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in destinations:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       region_kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,))


def prepare(timestep, position, velocity, acceleration, inv_mass, weights, direction, lower, upper, compliance,
            valid, iterations):
    """Pack unmodified memberships. Only sizes and iteration count specialize the graph."""
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching (E,P,3) particle vectors')
    envs, particles = position.shape[:2]
    if valid.dtype != np.bool_ or valid.shape != (envs, particles) or inv_mass.shape != valid.shape:
        raise ValueError('expected per-particle mass and boolean validity')
    if weights.ndim != 4 or len(weights) != envs or weights.shape[2:] != (2, particles):
        raise ValueError('expected (E,R,2,P) weights')
    shape = weights.shape[:2]
    limits = lower, upper, compliance
    if direction.shape != (*shape, 3) or any(field.shape != shape for field in limits):
        raise ValueError('expected (E,R,3) directions and (E,R) limits and compliance')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, weights,
                                                   direction, *limits)):
        raise TypeError('kernel simulation requires float32 arrays')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse masses')
    members = valid[:, None, None, :]
    if (members & (~np.isfinite(weights) | (weights < 0))).any():
        raise ValueError('expected finite nonnegative weights')
    used = (members & (weights > 0)).any(axis=-1).all(axis=-1)
    axes = direction[used]
    if not np.isfinite(axes).all() or any(abs(sum(axis * axis) ** .5 - 1) > 3 * np.finfo(np.float32).eps
                                          for axis in axes):
        raise ValueError('expected unit directions')
    if (any(not np.isfinite(field[used]).all() for field in limits) or (lower[used] > upper[used]).any()
            or (compliance[used] < 0).any()):
        raise ValueError('expected finite ordered limits and nonnegative compliance')
    model = Model(max(1, particles), max(1, shape[1]), int(iterations))
    if not particles:
        position = velocity = acceleration = np.zeros((envs, 1, 3), np.float32)
        inv_mass = np.zeros((envs, 1), np.float32)
        valid = np.zeros((envs, 1), bool)
    if not shape[1]:
        direction = np.zeros((envs, 1, 3), np.float32)
        lower = upper = compliance = np.zeros((envs, 1), np.float32)
    if not particles or not shape[1]:
        weights = np.zeros((envs, model.regions, 2, model.particles), np.float32)
    return model, SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 3)), initial_position=position,
                                  initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                                  weights=weights, direction=direction, lower=lower, upper=upper,
                                  compliance=compliance, valid=valid)


def unpack(batches, envs, particles, regions):
    """Remove physical padding and restore the region/particle axes."""
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:envs]
              for parts in zip(*batches, strict=True)]
    predicted, position, velocity, gap, gradient, multiplier, reaction, inactive = arrays
    gradient = gradient.reshape(envs, max(1, regions), max(1, particles), 3)
    return RegionGap(predicted[:, :particles], position[:, :particles], velocity[:, :particles], gap[:, :regions, 0],
                     gradient[:, :regions, :particles], multiplier[:, :regions, 0], reaction[:, :particles],
                     inactive[:, :regions, 0].astype(bool))


def pbd_region_gap(timestep, position, velocity, acceleration, inv_mass, weights, direction, lower, upper, compliance,
                   valid, iterations) -> RegionGap:
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, weights, direction, lower, upper,
                          compliance, valid, iterations)
    if not data.nenv:
        return RegionGap(position.copy(), position.copy(), velocity.copy(), lower.copy(),
                         np.empty((*lower.shape, position.shape[1], 3), np.float32), upper.copy(),
                         position.copy(), np.empty(lower.shape, bool))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    return unpack(batches, data.nenv, position.shape[1], lower.shape[1])
