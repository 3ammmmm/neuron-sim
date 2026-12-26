"""Resident variable-prefix XPBD chains, with one cold start per launch."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class Model(NamedTuple):
    particles: int
    chains: np.ndarray
    iterations: int


class ReelChainStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    available_length: np.ndarray
    end_segment: np.ndarray
    rest_length: np.ndarray
    multiplier: np.ndarray
    actual_change: np.ndarray
    drive_work: np.ndarray


BINDING = Binding('pbd_reel_chain', ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass',
                                     'segment_length', 'initial_length', 'reel_speed', 'min_length', 'max_length',
                                     'compliance', 'valid', 'constraint_valid'), ReelChainStep._fields)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _predict(cx):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        original = fields['initial_position'].cols(axis)
        step = cx.binary('mul_rows', fields['acceleration'].cols(axis), fields['timestep'])
        cx.issue('add', step, fields['initial_velocity'].cols(axis), step)
        cx.issue('mul_rows', step, step, fields['timestep'])
        cx.issue('add', step, original, step)
        cx.issue('copy_if', predicted.cols(axis), original, fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), step, dynamic)
        cx.release(step)
    cx.issue('copy', fields['position'], predicted)
    return mass, dynamic


def _budget(cx, segments):
    fields = cx.fields
    length = fields['available_length']
    speed = cx.select(fields['constraint_valid'], fields['reel_speed'], 0.)
    cx.issue('mul_rows', length, speed, fields['timestep'])
    cx.release(speed)
    cx.issue('add', length, fields['initial_length'], length)
    for bound, left, right in ((fields['min_length'], fields['min_length'], length),
                               (fields['max_length'], length, fields['max_length'])):
        clipped = cx.binary('greater', left, right)
        cx.issue('copy_if', length, bound, clipped)
        cx.release(clipped)
    cx.issue('sub', fields['actual_change'], length, fields['initial_length'])
    start = cx.binary('fill', length, 0.)
    terminal = cx.binary('fill', length, -1.)
    zero = cx.binary('fill', length, 0.)
    for edge in range(segments):
        capacity = fields['segment_length'].cols(edge)
        rest = fields['rest_length'].cols(edge)
        cx.issue('sub', rest, length, start)
        negative = cx.binary('lt', rest, 0.)
        cx.issue('copy_if', rest, zero, negative)
        cx.release(negative)
        cx.issue('add', start, start, capacity)
        partial = cx.binary('greater', start, length)
        full = cx.binary('le', partial, 0.)
        cx.issue('copy_if', rest, capacity, full)
        active = cx.binary('greater', rest, zero)
        cx.issue('add', terminal, terminal, active)
        _release(cx, partial, full, active)
    cx.issue('copy', fields['end_segment'], terminal)
    _release(cx, start, terminal, zero)


def _prefix(cx, column, chain):
    fields = cx.fields
    rest = fields['rest_length'].rows(column, 1)
    mask = cx.temp(len(chain) - 1, 1)
    zero = cx.binary('fill', mask.rows(0, 1), 0.)
    enabled = cx.binary('copy', fields['constraint_valid'].rows(column, 1))
    cx.issue('mul', enabled, enabled, fields['valid'].rows(chain[0], 1))
    for edge, node in enumerate(chain[1:]):
        active = mask.rows(edge, 1)
        cx.issue('greater', active, rest.cols(edge), zero)
        valid = cx.binary('copy', fields['valid'].rows(node, 1))
        required = cx.select(active, valid, 1.)
        cx.issue('mul', enabled, enabled, required)
        _release(cx, valid, required)
    cx.release(zero)
    cx.issue('mul_rows', mask, mask, enabled)
    cx.release(enabled)
    return mask


def _sum(cx, rows):
    total = cx.binary('copy', rows.rows(0, 1))
    for index in range(1, rows.shape[0]):
        cx.issue('add', total, total, rows.rows(index, 1))
    return total


def _geometry(cx, chain, path, weights, mask):
    position = cx.fields['position']
    start = conv.gather_static(cx, position, chain[:-1])
    delta = conv.gather_static(cx, position, chain[1:])
    cx.issue('sub', delta, delta, start)
    cx.release(start)
    for axis in range(3):
        component = delta.cols(axis)
        masked = cx.select(mask, component, 0.)
        cx.issue('copy', component, masked)
        cx.release(masked)
    squares = cx.binary('mul', delta, delta)
    norm2 = cx.temp(*mask.shape)
    cx.issue('sum_cols', norm2, squares)
    cx.release(squares)
    zero = cx.binary('fill', norm2, 0.)
    positive = cx.binary('greater', norm2, zero)
    cx.release(zero)
    safe = cx.select(positive, norm2, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    length = _inverse(cx, inverse)
    cx.issue('fill', norm2, norm2, 0.)
    cx.issue('copy_if', norm2, length, positive)
    cx.release(length)
    distance = _sum(cx, norm2)
    direction = _scale(cx, inverse, delta)
    _release(cx, positive, safe, norm2, delta, inverse)
    gradient = cx.temp(weights.shape[0], 3)
    cx.issue('fill', gradient, gradient, 0.)
    negative = cx.binary('neg', direction)
    conv.scatter_add_static(cx, gradient, path[:-1], negative)
    conv.scatter_add_static(cx, gradient, path[1:], direction)
    _release(cx, negative, direction)
    squares = cx.binary('mul', gradient, gradient)
    terms = cx.temp(*weights.shape)
    cx.issue('sum_cols', terms, squares)
    cx.issue('mul', terms, terms, weights)
    response = _sum(cx, terms)
    _release(cx, squares, terms)
    return distance, gradient, response


def _project(cx, column, chain, nodes, path, weights, mask, alpha):
    distance, gradient, response = _geometry(cx, chain, path, weights, mask)
    old = cx.fields['multiplier'].rows(column, 1)
    target = cx.fields['available_length'].rows(column, 1)
    zero = cx.binary('fill', old, 0.)
    movable = cx.binary('greater', response, zero)
    cx.issue('add', response, response, alpha)
    safe = cx.select(movable, response, 1.)
    inverse = _inverse(cx, safe)
    _release(cx, response, safe)
    residual = cx.binary('mul', alpha, old)
    cx.issue('sub', distance, target, distance)
    cx.issue('sub', residual, distance, residual)
    cx.issue('mul', residual, residual, inverse)
    cx.issue('add', residual, old, residual)
    negative = cx.binary('lt', residual, 0.)
    updated = cx.select(negative, residual, 0.)
    _release(cx, residual, negative, inverse, distance)
    change = cx.binary('sub', updated, old)
    cx.issue('copy_if', old, updated, movable)
    cx.issue('mul', change, change, movable)
    scale = cx.binary('mul_rows', weights, change)
    _release(cx, change, updated, movable, zero)
    moving = cx.binary('abs', scale)
    points = conv.gather_static(cx, cx.fields['position'], nodes)
    for axis in range(3):
        result = gradient.cols(axis)
        cx.issue('mul', result, result, scale)
        cx.issue('add', result, points.cols(axis), result)
        cx.issue('copy_if', points.cols(axis), result, moving)
    conv.scatter_static(cx, cx.fields['position'], nodes, points)
    _release(cx, gradient, scale, moving, points)


def emit(cx, model, constants):
    fields = cx.fields
    mass, dynamic = _predict(cx)
    _budget(cx, model.chains.shape[1] - 1)
    dt = fields['timestep']
    squared = cx.binary('mul', dt, dt)
    inv_squared = _inverse(cx, squared)
    cx.release(squared)
    alpha = cx.select(fields['constraint_valid'], fields['compliance'], 0.)
    cx.issue('mul_rows', alpha, alpha, inv_squared)
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    rows = []
    for column, chain in enumerate(model.chains.tolist()):
        nodes, path = np.unique(chain, return_inverse=True)
        weights = conv.gather_static(cx, mass, nodes.tolist())
        rows.append((column, chain, nodes.tolist(), path.tolist(), weights, _prefix(cx, column, chain)))
    cx.release(mass)
    for _ in range(model.iterations):
        for row in rows:
            _project(cx, *row, alpha.rows(row[0], 1))
    for row in rows:
        _release(cx, row[-2], row[-1])
    cx.release(alpha)
    work = fields['drive_work']
    cx.issue('fill', work, work, 0.)
    product = cx.binary('mul', multiplier, fields['actual_change'])
    cx.issue('mul_rows', product, product, inv_squared)
    loaded = cx.binary('lt', multiplier, 0.)
    nonzero = cx.binary('abs', fields['actual_change'])
    cx.issue('mul', loaded, loaded, nonzero)
    cx.issue('copy_if', work, product, loaded)
    _release(cx, product, loaded, nonzero, inv_squared)
    inverse = _inverse(cx, dt)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        diff = cx.binary('sub', fields['position'].cols(axis), fields['initial_position'].cols(axis))
        cx.issue('mul_rows', diff, diff, inverse)
        cx.issue('copy_if', velocity.cols(axis), diff, dynamic)
        cx.release(diff)
    _release(cx, inverse, dynamic)


def build(m, G=1):
    cx = conv.Context(G)
    particles = (m.particles, 3)
    chains = (max(1, len(m.chains)), 1)
    edges = (chains[0], m.chains.shape[1] - 1)
    scalar = (m.particles, 1)
    inputs = ((1, 1), particles, particles, particles, scalar, edges) + (chains,) * 5 + (scalar, chains)
    outputs = (particles,) * 3 + (chains, chains, edges, chains, chains, chains)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        integer = name in ('valid', 'constraint_valid', 'end_segment')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def reel_kernel(timestep, initial_position, initial_velocity, acceleration, inv_mass, segment_length,
                    initial_length, reel_speed, min_length, max_length, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, initial_position, initial_velocity, acceleration, inv_mass,
                                       segment_length, initial_length, reel_speed, min_length, max_length,
                                       compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in writes:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       reel_kernel, shapes[:len(inputs)], (np.float32,) * 11 + (np.int32,) * 2)


def prepare(timestep, position, velocity, acceleration, inv_mass, chains, segment_length, available_length,
            reel_speed, min_length, max_length, compliance, valid, constraint_valid, iterations):
    """Pack frame inputs without inspecting which segments are deployed."""
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if (position.ndim != 3 or position.shape[2] != 3 or position.shape != velocity.shape
            or position.shape != acceleration.shape):
        raise ValueError('expected matching (E,P,3) vectors')
    envs, particles = position.shape[:2]
    if (chains.ndim != 2 or chains.shape[1] < 2 or chains.dtype.kind not in 'iu'
            or (chains < 0).any() or (chains >= particles).any()):
        raise ValueError('expected integer chains with in-range nodes')
    params = (available_length, reel_speed, min_length, max_length, compliance)
    if (inv_mass.shape != (envs, particles) or valid.shape != inv_mass.shape
            or segment_length.shape != chains[:, 1:].shape
            or any(value.shape != (envs, len(chains)) for value in (*params, constraint_valid))):
        raise ValueError('invalid particle or reel shape')
    if (valid.dtype != bool or constraint_valid.dtype != bool or any(value.dtype != np.float32 for value in
            (position, velocity, acceleration, inv_mass, segment_length, *params))):
        raise TypeError('expected float32 arrays and boolean masks')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('invalid inverse mass')
    if not np.isfinite(segment_length).all() or (segment_length <= 0).any():
        raise ValueError('invalid segment capacity')
    if not ((0 <= min_length) & (min_length <= available_length) & (available_length <= max_length)
            & np.isfinite(max_length)).all():
        raise ValueError('invalid length limits')
    for column, capacities in enumerate(segment_length):
        if (max_length[:, column] > sum(capacities, np.float32(0))).any():
            raise ValueError('maximum length exceeds chain capacity')
    if not (np.isfinite(reel_speed[constraint_valid]) & np.isfinite(compliance[constraint_valid])
            & (compliance[constraint_valid] >= 0)).all():
        raise ValueError('invalid speed or compliance')
    if not len(chains):
        segment_length = np.ones((1, segment_length.shape[1]), np.float32)
        params = (np.zeros((envs, 1), np.float32),) * 5
        constraint_valid = np.zeros((envs, 1), bool)
    capacities = np.broadcast_to(segment_length, (envs, *segment_length.shape))
    values = (np.broadcast_to(dt, (envs, 1)), position, velocity, acceleration, inv_mass, capacities,
              *params, valid, constraint_valid)
    data = SimpleNamespace(nenv=envs, **dict(zip(BINDING.reads, values, strict=True)))
    return Model(particles, chains, int(iterations)), data


def unpack(model, batches, envs):
    arrays = []
    for index, parts in enumerate(zip(*batches, strict=True)):
        joined = np.concatenate(parts)
        array = joined.reshape(-1, *joined.shape[2:])[:envs]
        if index >= 3:
            array = array[:, :len(model.chains)]
            if index != 5:
                array = array[..., 0]
        arrays.append(array)
    return ReelChainStep(*arrays)


def pbd_reel_chain(timestep, position, velocity, acceleration, inv_mass, chains, segment_length, available_length,
                   reel_speed, min_length, max_length, compliance, valid, constraint_valid, iterations):
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, chains, segment_length,
                          available_length, reel_speed, min_length, max_length, compliance, valid,
                          constraint_valid, iterations)
    if not data.nenv or not model.particles:
        return ReelChainStep(position.copy(), position.copy(), velocity.copy(), available_length.copy(),
                             np.empty(available_length.shape, np.int32), np.empty((data.nenv, *segment_length.shape),
                             np.float32), available_length.copy(), available_length.copy(), available_length.copy())
    kernel = build(model)
    return unpack(model, [kernel.simulate_batch(*args) for args in kernel.batches(data)], data.nenv)
