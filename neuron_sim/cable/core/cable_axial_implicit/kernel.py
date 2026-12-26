"""Coupled axial backward Euler step on a static cable graph."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_recip, emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableAxialImplicit(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


BINDING = Binding('cable_axial_implicit', ('position', 'velocity', 'inv_mass', 'rest_length', 'stiffness',
                  'damping', 'external_force', 'dt', 'tension_only', 'fixed', 'moving'), CableAxialImplicit._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:3])


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for col in range(3):
        cx.issue('mul', result.cols(col), vector.cols(col), factor)
    return result


def _advance(cx, initial, rate, step):
    result = cx.binary('add', initial, _scale(cx, rate, step))
    frozen = cx.binary('le', step, 0.)
    for col in range(3):
        cx.issue('copy_if', result.cols(col), initial.cols(col), frozen)
    return result


def _mobility(cx, edges, impulse):
    """Only incident rows interact; collect the signed shared endpoint weights."""
    incident = {}
    matrix = {}
    for row, pair in enumerate(edges):
        for end, node in enumerate(pair):
            neighbors = incident.setdefault(node, [])
            neighbors.append((row, end))
            for col, other in neighbors:
                key = row, col
                weight = impulse.rows(node, 1)
                if end != other:
                    weight = cx.binary('neg', weight)
                matrix[key] = cx.binary('add', matrix[key], weight) if key in matrix else weight
    return matrix


def _solve(cx, matrix, rhs, active):
    """Sparse symmetric elimination with a diagonal pivot per edge and environment."""
    work = {}
    for (row, col), value in matrix.items():
        if row == col:
            work[row, col] = cx.binary('offset', value, 1.)
        else:
            both = cx.binary('mul', active.rows(row, 1), active.rows(col, 1))
            work[row, col] = cx.binary('mul', value, both)
    result = cx.binary('mul', rhs, active)
    factors = []
    for col in range(rhs.shape[0]):
        inverse = emit_recip(cx, work[col, col])
        tail = [row for row in range(col + 1, rhs.shape[0]) if (row, col) in work]
        column = []
        for index, row in enumerate(tail):
            factor = cx.binary('mul', work[row, col], inverse)
            column.append((row, factor))
            target = result.rows(row, 1)
            cx.issue('sub', target, target, cx.binary('mul', factor, result.rows(col, 1)))
            for other in tail[:index + 1]:
                term = cx.binary('mul', factor, work[other, col])
                key = row, other
                work[key] = cx.binary('sub', work[key], term) if key in work else cx.binary('neg', term)
        factors.append(column)
        target = result.rows(col, 1)
        cx.issue('mul', target, target, inverse)
    for col in reversed(range(len(factors))):
        target = result.rows(col, 1)
        for row, factor in factors[col]:
            cx.issue('sub', target, target, cx.binary('mul', factor, result.rows(row, 1)))
    return result


def _response(cx, matrix, rhs, eligible, unilateral, active, current):
    """Stop at the first bound, or reconsider released rows after a feasible solve.

    Fractions lie in [0, 1]; a minimum of 2 means no unilateral row hit a bound.
    A settled active set reproduces the same candidate on subsequent passes.
    """
    candidate = _solve(cx, matrix, rhs, active)
    negative = cx.binary('mul', unilateral, cx.binary('lt', candidate, 0.))
    delta = cx.binary('sub', current, candidate)
    inverse = emit_recip_or(cx, delta, negative, 0.)
    fraction = cx.select(negative, cx.binary('mul', current, inverse), 2.)
    count = rhs.shape[0]
    packed = cx.temp(1, count)
    for index in range(count):
        cx.issue('copy', packed.cols(index), fraction.rows(index, 1))
    distance = cx.temp(1, 1)
    cx.issue('min_cols', distance, packed)
    step = cx.binary('mul_rows', cx.binary('fill', rhs, 1.), distance)
    hit = cx.binary('mul', negative, cx.binary('le', cx.binary('sub', fraction, step), 0.))
    retained = cx.binary('sub', active, hit)
    partial = cx.binary('sub', current, cx.binary('mul', delta, step))
    residual = cx.binary('copy', rhs)
    for (row, col), value in matrix.items():
        if row != col:
            for dest, source in ((row, col), (col, row)):
                target = residual.rows(dest, 1)
                cx.issue('sub', target, target, cx.binary('mul', value, candidate.rows(source, 1)))
    released = cx.binary('sub', eligible, active)
    positive = cx.binary('greater', residual, cx.binary('fill', rhs, 0.))
    rejoined = cx.binary('add', active, cx.binary('mul', released, positive))
    feasible = cx.binary('ge', step, 1.5)
    cx.issue('mul', current, retained, partial)
    cx.issue('copy_if', current, candidate, feasible)
    cx.issue('copy', active, retained)
    cx.issue('copy_if', active, rejoined, feasible)


def _reaction(cx, total, support):
    reaction = cx.binary('fill', total, 0.)
    opposite = cx.binary('neg', total)
    for col in range(3):
        cx.issue('copy_if', reaction.cols(col), opposite.cols(col), support)
    return reaction


def emit(cx, edges):
    """Emit initialization, geometry, active-set pass, trial update and final reaction."""
    fields = cx.fields
    op = cx.binary
    position, velocity, mass = (fields[name] for name in BINDING.reads[:3])
    external, dt = fields['external_force'], fields['dt']
    ones = op('fill', mass, 1.)
    support = op('le', mass, 0.)
    cx.issue('copy_if', support, ones, fields['fixed'])
    cx.issue('copy_if', support, ones, fields['moving'])
    free = op('sub', ones, support)
    impulse = op('mul_rows', op('mul', mass, free), dt)
    advancing = cx.select(fields['moving'], ones, free)
    drift = op('mul_rows', advancing, dt)
    free_velocity = _advance(cx, velocity, external, impulse)
    if not edges:
        fields.update(node_force=external, reaction=_reaction(cx, external, support), velocity=free_velocity,
                      position=_advance(cx, position, free_velocity, drift))
        return (len(cx.ops),) * 4
    rest, spring, damper = (fields[name] for name in BINDING.reads[3:6])
    starts, ends = zip(*edges, strict=True)

    def difference(vector):
        return op('sub', _conv.gather_static(cx, vector, ends), _conv.gather_static(cx, vector, starts))

    free_delta = op('add', difference(position), difference(_scale(cx, free_velocity, drift)))
    relative = difference(free_velocity)
    mobility = _mobility(cx, edges, impulse)
    one = op('fill', rest, 1.)
    unilateral = cx.select(fields['tension_only'], one, 0.)
    squared = op('add', damper, op('mul_rows', spring, dt))
    cx.issue('copy_if', squared, one, op('le', op('mul_rows', one, dt), 0.))
    safe = cx.select(op('le', squared, 0.), one, squared)
    inverse = emit_rsqrt(cx, safe)
    scale = op('mul', squared, inverse)
    trial = op('copy', position)
    initial = len(cx.ops)
    tangent = difference(trial)
    undo = _rescale(cx, tangent)
    length, valid = _normalize(cx, tangent, 0.)
    slack = op('mul', unilateral, op('greater', rest, op('mul', length, undo)))
    eligible = op('mul', valid, op('sub', one, slack))
    extension = op('sub', emit_dot3(cx, tangent, free_delta), rest)
    rate = emit_dot3(cx, tangent, relative)
    rhs = op('mul', op('add', op('mul', spring, extension), op('mul', damper, rate)), inverse)
    scaled = _scale(cx, tangent, scale)
    matrix = {(row, col): op('mul', weight, emit_dot3(cx, scaled.rows(row, 1), scaled.rows(col, 1)))
              for (row, col), weight in mobility.items()}
    active, current = op('copy', eligible), op('fill', rhs, 0.)
    start = len(cx.ops)
    _response(cx, matrix, rhs, eligible, unilateral, active, current)
    stop = len(cx.ops)
    tension = cx.select(active, op('mul', scale, current), 0.)
    force = _scale(cx, tangent, tension)
    total = op('fill', external, 0.)
    _conv.scatter_add_static(cx, total, starts, force)
    _conv.scatter_add_static(cx, total, ends, op('neg', force))
    cx.issue('add', total, total, external)
    updated = _advance(cx, velocity, total, impulse)
    cx.issue('copy', trial, _advance(cx, position, updated, drift))
    finish = len(cx.ops)
    fields.update(tension=tension, node_force=total, reaction=_reaction(cx, total, support),
                  position=trial, velocity=updated)
    return initial, start, stop, finish


def _iterate(slots, stream, count):
    def body(index):
        _conv.execute_ops(slots, stream)

    nl.fori_loop(0, count, body, unroll=False)


def _rounds(slots, before, solve, after, iterations, passes):
    def body(index):
        _conv.execute_ops(slots, before)
        _iterate(slots, solve, passes)
        _conv.execute_ops(slots, after)

    nl.fori_loop(0, iterations, body, unroll=False)


def build(nnode, edges, iterations=3, G=1):
    """Specialize topology and loop bounds, leaving all material and state values dynamic."""
    if not isinstance(nnode, (int, np.integer)) or nnode < 1:
        raise ValueError('expected a positive node count')
    nnode = int(nnode)
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError('expected positive integer iterations')
    iterations = int(iterations)
    count = len(edges)
    passes = 2 * count + 1
    cx = _conv.Context(G)
    rows = (nnode, nnode, nnode, count, count, count, nnode, 1, count, nnode, nnode)
    for index, (name, size) in enumerate(zip(BINDING.reads, rows, strict=True)):
        if not size:
            continue
        cx.fields[name] = cx.temp(size, 3 if index in (0, 1, 6) else 1, nl.int32 if index >= 8 else nl.float32)
    reads = tuple(cx.fields)
    writes = BINDING.writes if count else BINDING.writes[1:]
    initial, start, stop, finish = emit(cx, edges.tolist())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops[:initial])
        if count:
            _rounds(slots, ops[initial:start], ops[start:stop], ops[stop:finish], iterations, passes)
        _conv.execute_ops(slots, ops[finish:])
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, velocity, inv_mass, rest_length, stiffness, damping, external_force, dt,
               tension_only, fixed, moving):
        return launch((position, velocity, inv_mass, rest_length, stiffness, damping, external_force, dt,
                       tension_only, fixed, moving))

    @nki.jit
    def isolated(position, velocity, inv_mass, external_force, dt, fixed, moving):
        return launch((position, velocity, inv_mass, external_force, dt, fixed, moving))

    types = tuple(np.int32 if name in BINDING.reads[8:] else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if count else isolated, shapes[:len(reads)], types, reads, writes)


def prepare(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
            iterations=3, tension_only=False, fixed=False, moving=False):
    """Validate and broadcast implicit axial step inputs into the local kernel binding."""
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or position.dtype != np.float32 or velocity.dtype != position.dtype):
        raise ValueError('expected matching (nenv, nnode, 3) float32 states')
    nenv, nnode = position.shape[:2]
    kernel = build(nnode, edges, iterations)
    nodes, segments = (nenv, nnode), (nenv, len(edges))
    masks = [np.broadcast_to(value, shape) for value, shape in zip((tension_only, fixed, moving),
                                                                 (segments, nodes, nodes), strict=True)]
    if any(value.dtype != np.bool_ for value in masks) or any((masks[1] & masks[2]).flat):
        raise ValueError('expected boolean masks and disjoint supports')
    values = (inv_mass, rest_length, stiffness, damping, external_force, dt)
    shapes = (nodes, segments, segments, segments, position.shape, (nenv, 1))
    inputs = [np.broadcast_to(np.asarray(value, np.float32), shape)
              for value, shape in zip(values, shapes, strict=True)]
    if any(not 0 <= item < np.inf for value in (*inputs[:4], inputs[5]) for item in value.flat):
        raise ValueError('invalid inverse mass, rest length, coefficients or dt')
    return kernel, _Data(nenv, position.dtype, position, velocity, *inputs, *masks, np.empty(segments, np.float32),
                         np.empty_like(position), np.empty_like(position))


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
        iterations=3, tension_only=False, fixed=False, moving=False) -> CableAxialImplicit:
    kernel, data = prepare(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
                           iterations, tension_only, fixed, moving)
    result = kernel.simulate(data)
    return CableAxialImplicit(*(getattr(result, name) for name in BINDING.writes))
