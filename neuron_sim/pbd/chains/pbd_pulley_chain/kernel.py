"""Unilateral XPBD on runtime-indexed, bounded pulley paths."""

from collections import namedtuple
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_pulley_chain', (
    'timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'ratio', 'rest_length', 'compliance',
    'paths', 'valid', 'constraint_valid', 'segment_count',
), ('predicted_position', 'position', 'velocity', 'multiplier', 'reaction', 'segment_length'))
PulleyChainStep = namedtuple('PulleyChainStep', BINDING.writes)


def _sum_rows(cx, source):
    rows, width = source.shape
    result = cx.temp(1, width)
    _chol._binary(cx, 'rhs_sum', _chol._pattern(cx, result, width, 1, 1, 0),
                  _chol._pattern(cx, source, width, rows, 1, width), None)
    cx.release(source)
    return result


def _scale_vectors(cx, vectors, factors):
    for axis in range(3):
        column = vectors.cols(axis)
        cx.issue('mul', column, column, factors)


def _prepare(cx, row, segments, mass, dt2):
    fields = cx.fields
    ids = fields['paths'].rows(row * (segments + 1), segments + 1)
    count = fields['segment_count'].rows(row, 1)
    enabled = cx.binary('ge', fields['constraint_valid'].rows(row, 1), 1)
    prefix = cx.temp(segments + 1, 1)
    for index in range(segments + 1):
        cx.issue('ge', prefix.rows(index, 1), count, max(index, 1))
    cx.issue('mul', enabled, enabled, prefix.rows(0, 1))
    matches = []
    zero = cx.binary('fill', enabled, 0.)
    for node in range(mass.shape[0]):
        match = cx.binary('ge', ids, node)
        upper = cx.binary('le', ids, node)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        cx.issue('mul', match, match, prefix)
        matches.append(match)
        invalid = cx.binary('le', fields['valid'].rows(node, 1), 0)
        blocked = _sum_rows(cx, cx.binary('mul_rows', match, invalid))
        cx.issue('copy_if', enabled, zero, blocked)
        cx.release(blocked)
        cx.release(invalid)
    cx.release(zero)
    for match in matches:
        cx.issue('mul_rows', match, match, enabled)
    active = cx.binary('mul_rows', prefix.rows(1, segments), enabled)
    cx.release(prefix)
    ratio = cx.select(active, fields['ratio'].rows(row * segments, segments), 0.)
    rest = cx.select(enabled, fields['rest_length'].rows(row, 1), 0.)
    compliance = cx.select(enabled, fields['compliance'].rows(row, 1), 0.)
    cx.release(enabled)
    alpha = emit_div(cx, compliance, dt2.cols(0))
    cx.release(compliance)
    return matches, active, ratio, rest, alpha


def _geometry(cx, points, matches, active):
    segments = active.shape[0]
    path = cx.temp(segments + 1, 3)
    cx.issue('fill', path, path, 0.)
    ones = cx.binary('fill', matches[0], 1.)
    for node, match in enumerate(matches):
        for axis in range(3):
            coordinate = cx.binary('mul_rows', ones, points.rows(node, 1).cols(axis))
            cx.issue('copy_if', path.cols(axis), coordinate, match)
            cx.release(coordinate)
    cx.release(ones)
    direction = cx.binary('sub', path.rows(1, segments), path.rows(0, segments))
    cx.release(path)
    length = _normalize(cx, direction)
    masked = cx.select(active, length, 0.)
    cx.release(length)
    return masked, direction


def _gradient(cx, matches, load):
    segments = load.shape[0]
    gradient = cx.temp(len(matches), 3)
    for node, match in enumerate(matches):
        incidence = cx.binary('sub', match.rows(1, segments), match.rows(0, segments))
        contributions = cx.binary('copy', load)
        _scale_vectors(cx, contributions, incidence)
        cx.release(incidence)
        total = _sum_rows(cx, contributions)
        cx.issue('copy', gradient.rows(node, 1), total)
        cx.release(total)
    return gradient


def _project(cx, points, mass, old, reaction, matches, active, ratio, rest, alpha):
    lengths, load = _geometry(cx, points, matches, active)
    cx.issue('mul', lengths, lengths, ratio)
    residual = _sum_rows(cx, lengths)
    cx.issue('sub', residual, residual, rest)
    penalty = cx.binary('mul', alpha, old)
    cx.issue('add', residual, residual, penalty)
    cx.release(penalty)
    _scale_vectors(cx, load, ratio)
    gradient = _gradient(cx, matches, load)
    squares = cx.binary('mul', gradient, gradient)
    weighted = cx.temp(*mass.shape)
    cx.issue('sum_cols', weighted, squares)
    cx.release(squares)
    cx.issue('mul', weighted, weighted, mass)
    response = _sum_rows(cx, weighted)
    zero = cx.binary('fill', response, 0.)
    movable = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('add', response, response, alpha)
    divisor = cx.select(movable, response, 1.)
    cx.release(response)
    tension = emit_div(cx, residual, divisor)
    cx.release(divisor)
    cx.release(residual)
    release = cx.binary('greater', old, tension)
    cx.issue('copy_if', tension, old, release)
    cx.release(release)
    applied = cx.select(movable, tension, 0.)
    cx.release(movable)
    cx.release(tension)
    cx.issue('sub', old, old, applied)
    factor = cx.binary('mul_rows', mass, applied)
    _scale_vectors(cx, gradient, factor)
    cx.release(factor)
    corrected = cx.binary('sub', points, gradient)
    changed = cx.binary('abs', gradient)
    cx.issue('copy_if', points, corrected, changed)
    cx.release(changed)
    cx.release(corrected)
    cx.release(gradient)
    for axis in range(3):
        column = load.cols(axis)
        cx.issue('mul_rows', column, column, applied)
    cx.release(applied)
    cx.issue('add', reaction, reaction, load)
    cx.release(load)


def emit(cx, model, constants):
    nodes, rows, segments, iterations = model
    fields = cx.fields
    original = fields['position']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    unit = cx.binary('greater', mass, zero)
    cx.release(zero)
    fields['predicted_position'] = cx.temp(nodes, 3)
    cx.fields = dict(fields, inv_mass=unit, force=fields['acceleration'], gravity=cx.temp(1, 3),
                     original_position=cx.temp(nodes, 3), predicted_velocity=cx.temp(nodes, 3),
                     dynamic=cx.temp(nodes, 1, nl.int32), fixed=cx.temp(nodes, 1, nl.int32))
    cx.issue('fill', cx.fields['gravity'], cx.fields['gravity'], 0.)
    pbd_predict.emit(cx, nodes, ())
    for name in ('gravity', 'original_position', 'predicted_velocity', 'dynamic', 'fixed'):
        cx.release(cx.fields[name])
    cx.release(unit)
    cx.fields = fields
    points = fields['position'] = cx.binary('copy', fields['predicted_position'])
    multiplier = fields['multiplier'] = cx.binary('fill', fields['rest_length'], 0.)
    reaction = cx.temp(rows * segments, 3)
    cx.issue('fill', reaction, reaction, 0.)
    dt2 = cx.binary('mul', fields['timestep'], fields['timestep'])
    paths = [_prepare(cx, row, segments, mass, dt2) for row in range(rows)]
    for _ in range(iterations):
        for row, path in enumerate(paths):
            _project(cx, points, mass, multiplier.rows(row, 1), reaction.rows(row * segments, segments), *path)
    cx.release(mass)
    lengths = fields['segment_length'] = cx.temp(rows * segments, 1)
    for row, (matches, active, ratio, rest, alpha) in enumerate(paths):
        final, direction = _geometry(cx, points, matches, active)
        cx.issue('copy', lengths.rows(row * segments, segments), final)
        for tile in (*matches, active, ratio, rest, alpha, final, direction):
            cx.release(tile)
    divisor = cx.binary('fill', reaction, 1.)
    cx.issue('mul_rows', divisor, divisor, dt2)
    cx.release(dt2)
    fields['reaction'] = emit_div(cx, reaction, divisor)
    cx.release(reaction)
    cx.release(divisor)
    fields['velocity'] = cx.temp(nodes, 3)
    cx.fields = dict(fields, original_position=original, projected_position=points)
    pbd_velocity_recovery.emit(cx, nodes, ())
    cx.fields = fields


def build(m, G=1):
    """Specialize only (nodes, row capacity, segment capacity, iterations)."""
    nodes, rows, segments, iterations = m
    if min(nodes, rows, segments) < 1 or iterations < 0:
        raise ValueError('expected positive capacities and nonnegative iterations')
    cx = _conv.Context(G)
    sizes = [(1, 3)] + [(nodes, 3)] * 3 + [(nodes, 1), (rows * segments, 1), (rows, 1), (rows, 1),
                                          (rows * (segments + 1), 1), (nodes, 1), (rows, 1), (rows, 1)]
    integers = ('paths', 'valid', 'constraint_valid', 'segment_count')
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
               paths, valid, constraint_valid, segment_count):
        args = (timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
                paths, valid, constraint_valid, segment_count)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _chol.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[slot])
            result.append(output)
        return tuple(result)

    dtypes = tuple(np.int32 if name in integers else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], dtypes)


def frame(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
          paths, valid, constraint_valid, iterations, *, segment_count=None):
    """Pack shared or per-environment paths. Counts specify the live segment prefix."""
    data = SimpleNamespace(**locals())
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if position.ndim != 3 or position.shape[-1] != 3 or any(
            field.shape != position.shape for field in (velocity, acceleration)):
        raise ValueError('expected matching (E,N,3) particle vectors')
    environments, nodes = position.shape[:2]
    if valid.shape != (environments, nodes) or inv_mass.shape != valid.shape:
        raise ValueError('expected (E,N) validity and inverse masses')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, ratio,
                                                   rest_length, compliance)):
        raise TypeError('expected float32 particle and constraint fields')
    if not np.isfinite(inv_mass[valid]).all() or not (inv_mass[valid] >= 0).all():
        raise ValueError('expected finite nonnegative inverse masses')
    if paths.ndim not in (2, 3) or paths.shape[-1] < 2 or paths.dtype.kind not in 'iu':
        raise ValueError('expected integer paths of at least two nodes')
    rows, width = paths.shape[-2:]
    segments = width - 1
    shape = (environments, rows)
    if any(field.shape != shape for field in (constraint_valid, compliance, rest_length)) or (
            ratio.shape != (*shape, segments)):
        raise ValueError('expected (E,C) row fields and (E,C,S) ratios')
    data.paths = np.broadcast_to(paths, (*shape, width))
    counts = np.asarray(segments if segment_count is None else segment_count)
    if counts.dtype.kind not in 'iu' or not ((counts >= 0) & (counts <= segments)).all():
        raise ValueError('expected integer segment counts within capacity')
    data.segment_count = np.broadcast_to(counts, shape)
    prefix = (np.arange(width) <= data.segment_count[..., None]) & (data.segment_count[..., None] > 0)
    indices = data.paths[prefix]
    if not ((indices >= 0) & (indices < nodes)).all():
        raise ValueError('path node outside particle range')
    for env in range(environments):
        for row in range(rows):
            count = int(data.segment_count[env, row])
            if not count or not constraint_valid[env, row] or not valid[env, data.paths[env, row, :count + 1]].all():
                continue
            for values in (rest_length[env, row], compliance[env, row], ratio[env, row, :count]):
                if not np.isfinite(values).all() or not (values >= 0).all():
                    raise ValueError('expected finite nonnegative active parameters')
    data.nenv = environments
    data.timestep = np.broadcast_to(step, (environments, 3))
    if not rows:
        data.paths = np.zeros((environments, 1, width), np.int32)
        data.ratio = np.zeros((environments, 1, segments), np.float32)
        for name in ('rest_length', 'compliance', 'constraint_valid', 'segment_count'):
            setattr(data, name, np.zeros((environments, 1), getattr(data, name).dtype))
    return (nodes, max(rows, 1), segments, int(iterations)), data


def pbd_pulley_chain(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
                     paths, valid, constraint_valid, iterations, *, segment_count=None):
    """Simulate a step; omitted segment_count means every path uses its full capacity."""
    model, data = frame(timestep, position, velocity, acceleration, inv_mass, ratio, rest_length, compliance,
                        paths, valid, constraint_valid, iterations, segment_count=segment_count)
    shapes = (position.shape,) * 3 + (rest_length.shape, (*ratio.shape, 3), ratio.shape)
    if not data.nenv or not model[0]:
        return PulleyChainStep(*(np.zeros(shape, np.float32) for shape in shapes))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    values = []
    for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True):
        batch = np.concatenate(parts).reshape(len(batches) * 128, -1)
        values.append(batch[:data.nenv, :prod(shape[1:])].reshape(shape))
    return PulleyChainStep(*values)
