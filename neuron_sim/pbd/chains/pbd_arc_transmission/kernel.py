"""Resident XPBD projection of signed, independently gated polyline sections."""

from collections import Counter
from itertools import pairwise
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class ArcTransmissionStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray
    arc_length: np.ndarray


BINDING = Binding('pbd_arc_transmission',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid', 'ratio', 'target',
                   'compliance', 'section_valid', 'constraint_valid'), ArcTransmissionStep._fields)


def _topology(paths):
    counts = [Counter(tuple(sorted(edge)) for edge in pairwise(path)) for path in paths]
    edges = sorted(set().union(*counts))
    start, end = zip(*edges, strict=True)
    incidence = [[(index, group[edge]) for index, edge in enumerate(edges) if edge in group] for group in counts]
    return start, end, incidence


def _predict(cx):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    original = fields['position']
    predicted = fields['predicted_position']
    step = fields['timestep']
    work = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', work, original, work)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), original.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    return mass, dynamic


def _parameters(cx, paths, inv_dt2):
    fields = cx.fields
    ones = cx.binary('fill', fields['inv_mass'], 1.)
    valid = cx.select(fields['valid'], ones, 0.)
    cx.release(ones)
    enabled = cx.binary('fill', fields['ratio'], 0.)
    active = cx.binary('fill', fields['target'], 0.)
    one = cx.binary('fill', active.rows(0, 1), 1.)
    for row, sections in enumerate(zip(*paths, strict=True)):
        row_valid = cx.select(fields['constraint_valid'].rows(row, 1), one, 0.)
        for section, path in enumerate(sections):
            index = row * len(paths) + section
            mask = enabled.rows(index, 1)
            cx.issue('copy_if', mask, row_valid, fields['section_valid'].rows(index, 1))
            for node in sorted(set(path)):
                cx.issue('mul', mask, mask, valid.rows(node, 1))
            cx.issue('copy_if', active.rows(row, 1), one, mask)
        cx.release(row_valid)
    cx.release(one)
    cx.release(valid)
    factors = cx.select(enabled, fields['ratio'], 0.)
    target = cx.select(active, fields['target'], 0.)
    alpha = cx.select(active, fields['compliance'], 0.)
    cx.issue('mul_rows', alpha, alpha, inv_dt2.cols(0))
    cx.release(active)
    return enabled, factors, target, alpha


def _accumulate(cx, dest, source, count):
    if count == 1:
        cx.issue('add', dest, dest, source)
    else:
        term = cx.binary('scale', source, float(count))
        cx.issue('add', dest, dest, term)
        cx.release(term)


def _geometry(cx, points, topology, arcs, factors=None):
    start, end, incidence = topology
    origin = conv.gather_static(cx, points, start)
    direction = conv.gather_static(cx, points, end)
    cx.issue('sub', direction, direction, origin)
    cx.release(origin)
    lengths = _normalize(cx, direction)
    cx.issue('fill', arcs, arcs, 0.)
    if factors is not None:
        weights = cx.binary('fill', lengths, 0.)
    for section, terms in enumerate(incidence):
        arc = arcs.rows(section, 1)
        for edge, count in terms:
            _accumulate(cx, arc, lengths.rows(edge, 1), count)
            if factors is not None:
                _accumulate(cx, weights.rows(edge, 1), factors.rows(section, 1), count)
    cx.release(lengths)
    if factors is None:
        cx.release(direction)
        return None
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), weights)
    cx.release(weights)
    gradient = cx.binary('fill', points, 0.)
    cx.issue('neg', direction, direction)
    conv.scatter_add_static(cx, gradient, start, direction)
    cx.issue('neg', direction, direction)
    conv.scatter_add_static(cx, gradient, end, direction)
    cx.release(direction)
    return gradient


def _project(cx, points, mass, dynamic, gradient, arcs, factors, target, alpha, multiplier):
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, mass)
    response = cx.binary('fill', target, 0.)
    for node in range(terms.shape[0]):
        cx.issue('add', response, response, terms.rows(node, 1))
    cx.release(terms)
    residual = cx.binary('fill', target, 0.)
    products = cx.binary('mul', arcs, factors)
    for section in range(arcs.shape[0]):
        cx.issue('add', residual, residual, products.rows(section, 1))
    cx.release(products)
    cx.issue('sub', residual, target, residual)
    history = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, history)
    cx.release(history)
    zero = cx.binary('fill', target, 0.)
    movable = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(movable, response, 1.)
    numerator = cx.select(movable, residual, 0.)
    for tile in (response, residual, movable):
        cx.release(tile)
    change = emit_div(cx, numerator, denominator)
    cx.release(numerator)
    cx.release(denominator)
    cx.issue('add', multiplier, multiplier, change)
    reaction = cx.fields['reaction']
    for axis in range(3):
        load = gradient.cols(axis)
        cx.issue('mul_rows', load, load, change)
        support = cx.binary('sub', reaction.cols(axis), load)
        cx.issue('copy_if', support, reaction.cols(axis), dynamic)
        cx.issue('copy', reaction.cols(axis), support)
        cx.release(support)
        cx.issue('mul', load, load, mass)
        updated = cx.binary('add', points.cols(axis), load)
        magnitude = cx.binary('abs', load)
        cx.issue('copy_if', points.cols(axis), updated, magnitude)
        cx.release(magnitude)
        cx.release(updated)
    cx.release(change)
    cx.release(gradient)


def _sweeps(cx, paths, iterations, points, mass, dynamic):
    fields = cx.fields
    rows = [_topology(sections) for sections in zip(*paths, strict=True)]
    step = fields['timestep']
    squared = cx.binary('mul', step, step)
    inv_dt2 = emit_recip(cx, squared)
    cx.release(squared)
    enabled, factors, target, alpha = _parameters(cx, paths, inv_dt2)
    multiplier, reaction = fields['multiplier'], fields['reaction']
    cx.issue('fill', multiplier, multiplier, 0.)
    width = len(paths)
    for _ in range(iterations):
        for row, topology in enumerate(rows):
            arcs = fields['arc_length'].rows(row * width, width)
            ratios = factors.rows(row * width, width)
            gradient = _geometry(cx, points, topology, arcs, ratios)
            _project(cx, points, mass, dynamic, gradient, arcs, ratios, target.rows(row, 1),
                     alpha.rows(row, 1), multiplier.rows(row, 1))
    for tile in (factors, target, alpha):
        cx.release(tile)
    for row, topology in enumerate(rows):
        arcs = fields['arc_length'].rows(row * width, width)
        _geometry(cx, points, topology, arcs)
        masked = cx.select(enabled.rows(row * width, width), arcs, 0.)
        cx.issue('copy', arcs, masked)
        cx.release(masked)
    cx.release(enabled)
    cx.issue('mul_rows', reaction, reaction, inv_dt2)
    cx.release(inv_dt2)


def emit(cx, model, constants):
    paths, iterations = model
    fields = cx.fields
    mass, dynamic = _predict(cx)
    points = cx.binary('copy', fields['predicted_position'])
    cx.issue('fill', fields['reaction'], fields['reaction'], 0.)
    if len(paths[0]):
        _sweeps(cx, paths, iterations, points, mass, dynamic)
    cx.release(mass)
    velocity = fields['velocity']
    delta = cx.binary('sub', points, fields['position'])
    inverse = emit_recip(cx, fields['timestep'])
    cx.issue('mul_rows', delta, delta, inverse)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), delta.cols(axis), dynamic)
    cx.issue('copy', fields['position'], points)
    for tile in (points, delta, inverse, dynamic):
        cx.release(tile)


def build(paths, nparticle, iterations, G=1):
    """Specialize only on shared paths, particle count and sweep count."""
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not len(paths) or any(path.ndim != 2 or path.dtype.kind not in 'iu' or path.shape[1] < 2
                             or len(path) != len(paths[0]) or any(not 0 <= node < nparticle for node in path.flat)
                             for path in paths):
        raise ValueError('expected shared (C,K) paths with in-range nodes')
    paths = tuple(path.tolist() for path in paths)
    count = len(paths[0])
    cx = conv.Context(G)
    reads = BINDING.reads if count else BINDING.reads[:6]
    writes = BINDING.writes if count else ('predicted_position', 'position', 'velocity', 'reaction')
    for name in dict.fromkeys(reads + writes):
        if name == 'timestep':
            shape = (1, 3)
        elif name in ('target', 'compliance', 'constraint_valid', 'multiplier'):
            shape = (count, 1)
        elif name in ('ratio', 'section_valid', 'arc_length'):
            shape = (count * len(paths), 1)
        else:
            shape = (nparticle, 1 if name in ('valid', 'inv_mass') else 3)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name.endswith('valid') else nl.float32)
    emit(cx, (paths, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    inputs = len(reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def arc_kernel(timestep, position, velocity, acceleration, inv_mass, valid, ratio=None, target=None,
                   compliance=None, section_valid=None, constraint_valid=None):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        args = (timestep, position, velocity, acceleration, inv_mass, valid, ratio, target, compliance,
                section_valid, constraint_valid)
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name.endswith('valid') else np.float32 for name in reads)
    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       arc_kernel, shapes[:inputs], types, input_names=reads, output_names=writes)


def pbd_arc_transmission(timestep, position, velocity, acceleration, inv_mass, ratio, target, compliance,
                         paths, valid, section_valid, constraint_valid, iterations) -> ArcTransmissionStep:
    """Pack standalone float32 particle fields and run the NKI simulator."""
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected (E,N,3) particle vectors')
    nenv, nodes = position.shape[:2]
    kernel = build(paths, nodes, iterations)
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive timestep')
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv, 3)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, ratio=ratio, target=target,
                           compliance=compliance, valid=valid, section_valid=section_valid,
                           constraint_valid=constraint_valid)
    rows = (nenv, len(paths[0]))
    sections = (*rows, len(paths))
    shapes = ((nenv, 3), position.shape, position.shape, position.shape, (nenv, nodes), (nenv, nodes),
              sections, rows, rows, sections, rows)
    for name, shape in zip(kernel.reads, shapes, strict=True):
        field = getattr(data, name)
        if field.dtype != (np.bool_ if name.endswith('valid') else np.float32):
            raise TypeError('expected float32 fields and boolean masks')
        if field.shape != shape:
            raise ValueError(f'invalid shape for {name}')
    shapes = [position.shape] * 3 + [target.shape, position.shape, ratio.shape]
    outputs = ArcTransmissionStep(*(np.empty(shape, np.float32) for shape in shapes))
    for batch, args in enumerate(kernel.batches(data)):
        for name, tile in zip(kernel.output_names, kernel.simulate_batch(*args), strict=True):
            dest = getattr(outputs, name)
            chunk = dest[batch * 128:(batch + 1) * 128]
            chunk[:] = tile[:len(chunk)].reshape(chunk.shape)
    return outputs
