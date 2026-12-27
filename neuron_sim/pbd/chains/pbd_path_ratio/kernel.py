"""Resident XPBD projection of paired polyline lengths."""

from collections import Counter
from itertools import pairwise
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class CompliantStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


BINDING = Binding('pbd_path_ratio',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'ratio', 'offset', 'compliance',
                   'valid', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'multiplier',
                   'length_a', 'length_b', 'active'))


def _topology(first, second):
    counts = [Counter(tuple(sorted(edge)) for edge in pairwise(path.tolist())) for path in (first, second)]
    edges = sorted(counts[0].keys() | counts[1].keys())
    nodes = sorted({node for edge in edges for node in edge})
    local = {node: index for index, node in enumerate(nodes)}
    ends = tuple([local[node] for node in side] for side in zip(*edges, strict=True))
    return nodes, ends, [(counts[0][edge], counts[1][edge]) for edge in edges]


def _geometry(cx, points, ends):
    start = conv.gather_static(cx, points, ends[0])
    delta = conv.gather_static(cx, points, ends[1])
    cx.issue('sub', delta, delta, start)
    cx.release(start)
    return delta, _normalize(cx, delta)


def _sum(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for index in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(index, 1))
    return total


def _project(cx, row, topology, coefficient, alpha, mass):
    fields = cx.fields
    nodes, ends, _ = topology
    points = conv.gather_static(cx, fields['projected_position'], nodes)
    direction, lengths = _geometry(cx, points, ends)
    cx.issue('mul', lengths, lengths, coefficient)
    residual = _sum(cx, lengths)
    cx.release(lengths)
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), coefficient)
    gradient = cx.binary('fill', points, 0.)
    negative = cx.binary('neg', direction)
    conv.scatter_add_static(cx, gradient, ends[0], negative)
    cx.release(negative)
    conv.scatter_add_static(cx, gradient, ends[1], direction)
    cx.release(direction)

    squares = cx.binary('mul', gradient, gradient)
    terms = cx.temp(len(nodes), 1)
    cx.issue('sum_cols', terms, squares)
    cx.release(squares)
    weights = conv.gather_static(cx, mass, nodes)
    cx.issue('mul', terms, terms, weights)
    response = _sum(cx, terms)
    cx.release(terms)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    enabled = cx.select(fields['active'].rows(row, 1), positive, 0.)
    cx.release(positive)
    multiplier = fields['multiplier'].rows(row, 1)
    history = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, fields['offset'].rows(row, 1))
    cx.issue('add', residual, residual, history)
    cx.release(history)
    cx.issue('neg', residual, residual)
    cx.issue('add', response, response, alpha)
    numerator = cx.select(enabled, residual, 0.)
    divisor = cx.select(enabled, response, 1.)
    cx.release(enabled)
    cx.release(residual)
    cx.release(response)
    change = emit_div(cx, numerator, divisor, exact=True)
    cx.release(numerator)
    cx.release(divisor)
    cx.issue('add', multiplier, multiplier, change)
    cx.issue('mul_rows', weights, weights, change)
    cx.release(change)
    for axis in range(3):
        cx.issue('mul', gradient.cols(axis), gradient.cols(axis), weights)
    cx.release(weights)
    updated = cx.binary('add', points, gradient)
    cx.issue('abs', gradient, gradient)
    zero = cx.binary('fill', gradient, 0.)
    cx.issue('greater', gradient, gradient, zero)
    cx.release(zero)
    cx.issue('copy_if', points, updated, gradient)
    cx.release(updated)
    cx.release(gradient)
    conv.scatter_static(cx, fields['projected_position'], nodes, points)
    cx.release(points)


def emit(cx, model, constants):
    """Inline one step; model is (particle count, path_a, path_b, rounds)."""
    _, path_a, path_b, rounds = model
    fields = cx.fields
    step = fields['timestep']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    predicted, projected = fields['predicted_position'], fields['projected_position']
    work = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', work, fields['position'], work)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), fields['position'].cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', projected, predicted)
    for name in ('multiplier', 'length_a', 'length_b', 'active'):
        cx.issue('fill', fields[name], fields[name], 0)

    rows = [_topology(first, second) for first, second in zip(path_a, path_b, strict=True)]
    dt2 = cx.binary('mul', step.cols(0), step.cols(0))
    divisor = cx.binary('fill', fields['compliance'], 1.)
    cx.issue('mul_rows', divisor, divisor, dt2)
    cx.release(dt2)
    alpha = emit_div(cx, fields['compliance'], divisor, exact=True)
    cx.release(divisor)
    coefficients = []
    for row, (nodes, _, counts) in enumerate(rows):
        active = fields['active'].rows(row, 1)
        cx.issue('copy', active, fields['constraint_valid'].rows(row, 1))
        for node in nodes:
            cx.issue('mul', active, active, fields['valid'].rows(node, 1))
        ratio = cx.select(active, fields['ratio'].rows(row, 1), 0.)
        coefficient = cx.temp(len(counts), 1)
        for index, (left, right) in enumerate(counts):
            part = coefficient.rows(index, 1)
            cx.issue('scale', part, ratio, -float(right))
            cx.issue('offset', part, part, float(left))
        cx.release(ratio)
        coefficients.append(coefficient)

    for _ in range(rounds):
        for row, topology in enumerate(rows):
            _project(cx, row, topology, coefficients[row], alpha.rows(row, 1), mass)
    cx.release(alpha)
    cx.release(mass)
    for coefficient in coefficients:
        cx.release(coefficient)
    for row, (nodes, ends, counts) in enumerate(rows):
        points = conv.gather_static(cx, projected, nodes)
        direction, lengths = _geometry(cx, points, ends)
        cx.release(direction)
        cx.release(points)
        for side, name in enumerate(('length_a', 'length_b')):
            total = fields[name].rows(row, 1)
            for index, pair in enumerate(counts):
                if pair[side]:
                    term = cx.binary('scale', lengths.rows(index, 1), float(pair[side]))
                    cx.issue('add', total, total, term)
                    cx.release(term)
        cx.release(lengths)
    displacement = cx.binary('sub', projected, fields['position'])
    dt = cx.binary('fill', displacement, 1.)
    cx.issue('mul_rows', dt, dt, step)
    speed = emit_div(cx, displacement, dt, exact=True)
    cx.release(displacement)
    cx.release(dt)
    recovered = fields['recovered_velocity']
    cx.issue('fill', recovered, recovered, 0.)
    for axis in range(3):
        cx.issue('copy_if', recovered.cols(axis), speed.cols(axis), dynamic)
    cx.release(speed)
    cx.release(dynamic)


def build(m, G=1):
    """Specialize only topology and iteration count, not frame parameters."""
    particles, path_a, path_b, rounds = m
    if not isinstance(rounds, (int, np.integer)) or isinstance(rounds, bool) or rounds < 0:
        raise ValueError('expected nonnegative integer iterations')
    for path in (path_a, path_b):
        if (path.ndim != 2 or path.shape[1] < 2 or path.dtype.kind not in 'iu'
                or (path < 0).any() or (path >= particles).any()):
            raise ValueError('expected integer paths with in-range particle indices')
    if len(path_a) != len(path_b):
        raise ValueError('expected paired paths')
    cx = conv.Context(G)
    masks = ('valid', 'constraint_valid', 'active')
    for name in (*BINDING.reads, *BINDING.writes):
        if name == 'timestep':
            shape = (1, 3)
        elif name in ('valid', 'inv_mass'):
            shape = (particles, 1)
        elif name in ('ratio', 'offset', 'compliance', 'constraint_valid', 'multiplier',
                      'length_a', 'length_b', 'active'):
            shape = (max(1, len(path_a)), 1)
        else:
            shape = (particles, 3)
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in masks else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def ratio_kernel(timestep, position, velocity, acceleration, inv_mass, ratio, offset, compliance,
                     valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, ratio, offset,
                                       compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       ratio_kernel, shapes[:inputs], (np.float32,) * 8 + (np.int32,) * 2)


def pbd_path_ratio(timestep, position, velocity, acceleration, inv_mass, ratio, offset, compliance,
                   path_a, path_b, valid, constraint_valid, iterations) -> CompliantStep:
    """Run the float32 NKI simulator and return the four path-ratio step fields."""
    step = np.asarray(timestep, dtype=np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected positive finite scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or not position.shape == velocity.shape == acceleration.shape:
        raise ValueError('expected matching particle vectors')
    nenv, particles, _ = position.shape
    kernel = build((particles, path_a, path_b, iterations))
    count = len(path_a)
    parameters = (ratio, offset, compliance)
    if not valid.shape == inv_mass.shape == (nenv, particles) or any(
            array.shape != (nenv, count) for array in (*parameters, constraint_valid)):
        raise ValueError('expected particle and constraint fields with matching shapes')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_ or any(
            array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, *parameters)):
        raise TypeError('expected float32 inputs and boolean masks')
    if (inv_mass[valid] < 0).any() or not np.isfinite(inv_mass[valid]).all():
        raise ValueError('expected finite nonnegative inverse mass')
    active = constraint_valid & valid[:, path_a].all(axis=2) & valid[:, path_b].all(axis=2)
    if any(not np.isfinite(array[active]).all() for array in parameters) or (compliance[active] < 0).any():
        raise ValueError('expected finite active parameters and nonnegative compliance')
    if not nenv or not particles:
        return CompliantStep(position.copy(), position.copy(), velocity.copy(), compliance.copy())
    if not count:
        ratio = offset = compliance = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(step, (nenv, 3)), position=position,
                           velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                           ratio=ratio, offset=offset, compliance=compliance, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args)[:4] for args in kernel.batches(data)]
    arrays = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    return CompliantStep(*arrays[:3], arrays[3][:, :count, 0])
