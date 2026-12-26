"""Resident, sequential XPBD projections for open and closed polylines."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pbd_curve_length',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass',
                   'rest_length', 'compliance', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier', 'active'))


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, fields['initial_velocity'], work)
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, fields['original_position'], work)
    prediction = fields['predicted_position']
    cx.issue('fill', prediction, prediction, 0.)
    for axis in range(3):
        cx.issue('copy_if', prediction.cols(axis), fields['original_position'].cols(axis), fields['valid'])
        cx.issue('copy_if', prediction.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', fields['position'], prediction)
    return dynamic


def _recover(cx, dynamic):
    fields = cx.fields
    velocity = fields['velocity']
    delta = cx.binary('sub', fields['position'], fields['original_position'])
    inverse = emit_recip(cx, fields['timestep'], seed=lambda ctx, step: ctx.binary('recip_exact', step), steps=0)
    cx.issue('mul_rows', delta, delta, inverse)
    cx.release(inverse)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), delta.cols(axis), dynamic)
    cx.release(delta)
    cx.release(dynamic)


def _sum_rows(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(row, 1))
    cx.release(values)
    return total


def _geometry(cx, points, path, weights):
    start = conv.gather_static(cx, points, path[:-1])
    tangent = conv.gather_static(cx, points, path[1:])
    cx.issue('sub', tangent, tangent, start)
    cx.release(start)
    length = _sum_rows(cx, _normalize(cx, tangent))
    gradient = cx.binary('fill', points, 0.)
    outgoing = cx.binary('neg', tangent)
    conv.scatter_add_static(cx, gradient, path[:-1], outgoing)
    cx.release(outgoing)
    conv.scatter_add_static(cx, gradient, path[1:], tangent)
    cx.release(tangent)
    squares = cx.binary('mul', gradient, gradient)
    terms = cx.temp(weights.shape[0], 1)
    cx.issue('sum_cols', terms, squares)
    cx.release(squares)
    cx.issue('mul', terms, terms, weights)
    return length, gradient, _sum_rows(cx, terms)


def _project(cx, column, nodes, path, alpha):
    fields = cx.fields
    points = conv.gather_static(cx, fields['position'], nodes)
    weights = conv.gather_static(cx, fields['inv_mass'], nodes)
    length, gradient, response = _geometry(cx, points, path, weights)
    multiplier = fields['multiplier'].rows(column, 1)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    movable = cx.select(fields['active'].rows(column, 1), positive, 0.)
    cx.release(positive)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(movable, response, 1.)
    cx.release(response)
    cx.issue('sub', length, fields['rest_length'].rows(column, 1), length)
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', length, length, penalty)
    cx.release(penalty)
    residual = cx.select(movable, length, 0.)
    cx.release(length)
    cx.release(movable)
    change = emit_div(cx, residual, denominator)
    cx.release(residual)
    cx.release(denominator)
    cx.issue('add', multiplier, multiplier, change)
    cx.issue('mul_rows', weights, weights, change)
    cx.release(change)
    magnitude = cx.binary('abs', weights)
    zero = cx.binary('fill', weights, 0.)
    update = cx.binary('greater', magnitude, zero)
    cx.release(magnitude)
    cx.release(zero)
    for axis in range(3):
        cx.issue('mul', gradient.cols(axis), gradient.cols(axis), weights)
    cx.issue('add', gradient, points, gradient)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), gradient.cols(axis), update)
    conv.scatter_static(cx, fields['position'], nodes, points)
    for tile in (points, weights, update, gradient):
        cx.release(tile)


def emit(cx, model, constants):
    paths, iterations = model
    fields = cx.fields
    dynamic = _predict(cx)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    cx.issue('copy', fields['active'], fields['constraint_valid'])
    for column, (nodes, _) in enumerate(paths):
        active = fields['active'].rows(column, 1)
        for node in nodes:
            cx.issue('mul', active, active, fields['valid'].rows(int(node), 1))
    if iterations:
        step = fields['timestep'].cols(0)
        square = cx.binary('mul', step, step)
        divisor = cx.binary('fill', fields['compliance'], 1.)
        cx.issue('mul_rows', divisor, divisor, square)
        cx.release(square)
        alpha = emit_div(cx, fields['compliance'], divisor)
        cx.release(divisor)
        for _ in range(iterations):
            for column, (nodes, path) in enumerate(paths):
                _project(cx, column, nodes, path, alpha.rows(column, 1))
        cx.release(alpha)
    _recover(cx, dynamic)


def build(chains, closed, nparticle, iterations, G=1):
    """Specialize the static topology and sweep count, not the frame data."""
    closed = np.asarray(closed)
    if closed.shape != (len(chains),) or closed.dtype != np.bool_:
        raise ValueError('expected one boolean closed flag per chain')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    paths = []
    for chain, loop in zip(chains, closed, strict=True):
        chain = np.asarray(chain)
        if chain.ndim != 1 or len(chain) < 2 or chain.dtype.kind not in 'iu':
            raise ValueError('expected at least two integer indices per chain')
        if any(not 0 <= int(node) < nparticle for node in chain):
            raise ValueError('particle index out of range')
        nodes = sorted(set(map(int, chain)))
        local = {node: index for index, node in enumerate(nodes)}
        path = [local[int(node)] for node in chain]
        if loop:
            path.append(path[0])
        paths.append((nodes, path))
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        constraint = name in ('rest_length', 'compliance', 'constraint_valid', 'multiplier', 'active')
        rows = len(paths) if constraint else (1 if name == 'timestep' else nparticle)
        width = 1 if constraint or name in ('valid', 'inv_mass') else 3
        dtype = nl.int32 if name in ('valid', 'constraint_valid', 'active') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, (paths, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def curve_kernel(timestep, original_position, initial_velocity, acceleration, inv_mass,
                     rest_length, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       rest_length, compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       curve_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 7 + (np.int32,) * 2)
