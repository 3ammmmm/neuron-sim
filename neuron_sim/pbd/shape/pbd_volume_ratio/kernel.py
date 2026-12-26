"""Ordered compliant volume-ratio projections on resident particle tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_volume_ratio',
                  ('position', 'velocity', 'acceleration', 'inv_mass', 'target_ratio', 'compliance',
                   'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier'))


def _sum_rows(cx, values, indices):
    total = cx.binary('copy', values.rows(int(indices[0]), 1))
    for index in indices[1:]:
        cx.issue('add', total, total, values.rows(int(index), 1))
    return total


def _joint(cx, points, cells, sides, ratio):
    origin, second, third, fourth = [conv.gather_static(cx, points, column) for column in cells.T]
    for edge in (second, third, fourth):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normals = (emit_cross(cx, third, fourth), emit_cross(cx, fourth, second), emit_cross(cx, second, third))
    triples = emit_dot3(cx, second, normals[0])
    for edge in (second, third, fourth):
        cx.release(edge)
    first = cx.binary('add', normals[0], normals[1])
    cx.issue('add', first, first, normals[2])
    cx.issue('neg', first, first)
    corners = (first, *normals)
    regions = []
    for mask, factor in zip(sides, (ratio.cols(1), ratio.cols(0)), strict=True):
        selected = np.flatnonzero(mask)
        volume = _sum_rows(cx, triples, selected)
        gradient = cx.binary('fill', points, 0.)
        for column, contribution in zip(cells.T, corners, strict=True):
            for index in selected:
                row = gradient.rows(int(column[index]), 1)
                cx.issue('add', row, row, contribution.rows(int(index), 1))
        cx.issue('scale', volume, volume, 1 / 6)
        cx.issue('mul', volume, volume, factor)
        cx.issue('scale', gradient, gradient, 1 / 6)
        for axis in range(3):
            component = gradient.cols(axis)
            cx.issue('mul_rows', component, component, factor)
        regions.append((volume, gradient))
    for tile in (*corners, triples):
        cx.release(tile)
    for left, right in zip(*regions, strict=True):
        cx.issue('sub', left, left, right)
        cx.release(right)
    return regions[0]


def _project(cx, position, pair, nodes, cells, sides, enabled, alpha, ratio):
    fields = cx.fields
    points = conv.gather_static(cx, position, nodes)
    residual, gradient = _joint(cx, points, cells, sides, ratio)
    weights = conv.gather_static(cx, fields['inv_mass'], nodes)
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, weights)
    response = _sum_rows(cx, terms, range(len(nodes)))
    cx.release(terms)
    zero = cx.binary('fill', response, 0.)
    positive = cx.binary('greater', response, zero)
    cx.release(zero)
    active = cx.select(enabled, positive, 0.)
    cx.release(positive)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(active, response, 1.)
    cx.release(response)
    multiplier = fields['multiplier'].rows(pair, 1)
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, residual, penalty)
    cx.release(penalty)
    cx.issue('neg', residual, residual)
    numerator = cx.select(active, residual, 0.)
    cx.release(residual)
    cx.release(active)
    change = emit_div(cx, numerator, denominator)
    cx.release(numerator)
    cx.release(denominator)
    cx.issue('add', multiplier, multiplier, change)
    cx.issue('mul_rows', weights, weights, change)
    cx.release(change)
    magnitude = cx.binary('abs', weights)
    zero = cx.binary('fill', weights, 0.)
    moving = cx.binary('greater', magnitude, zero)
    cx.release(magnitude)
    cx.release(zero)
    for axis in range(3):
        component = gradient.cols(axis)
        cx.issue('mul', component, component, weights)
        cx.issue('add', component, component, points.cols(axis))
        cx.issue('copy_if', points.cols(axis), component, moving)
    conv.scatter_static(cx, position, nodes, points)
    for tile in (moving, weights, gradient, points):
        cx.release(tile)


def emit(cx, model, constants):
    """Rebind position and velocity to new slots, retaining the original snapshot."""
    timestep, particles, endpoints, membership, iterations = model
    fields = cx.fields
    initial, velocity = fields['position'], fields['velocity']
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    positive = cx.binary('greater', mass, zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    cx.release(zero)
    work = cx.binary('scale', fields['acceleration'], timestep)
    cx.issue('add', work, work, velocity)
    cx.issue('scale', work, work, timestep)
    cx.issue('add', work, work, initial)
    predicted = fields['predicted_position']
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', predicted.cols(axis), initial.cols(axis), fields['valid'])
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    position = fields['position'] = cx.binary('copy', predicted)
    multiplier = fields['multiplier']
    cx.issue('fill', multiplier, multiplier, 0.)
    pairs = []
    for pair, sides in enumerate(membership):
        if not iterations or not sides.any(axis=1).all():
            continue
        selected = sides.any(axis=0)
        cells = endpoints[selected]
        nodes, local = np.unique(cells, return_inverse=True)
        enabled = cx.temp(1, 1, nl.int32)
        cx.issue('copy', enabled, fields['constraint_valid'].rows(pair, 1))
        for node in nodes:
            cx.issue('mul', enabled, enabled, fields['valid'].rows(int(node), 1))
        alpha = cx.select(enabled, fields['compliance'].rows(pair, 1), 0.)
        cx.issue('scale', alpha, alpha, float(1 / np.float32(timestep**2)))
        ratio = cx.temp(1, 2)
        cx.issue('fill', ratio, ratio, 0.)
        for side in range(2):
            cx.issue('copy_if', ratio.cols(side), fields['target_ratio'].rows(pair, 1).cols(side), enabled)
        pairs.append((pair, nodes, local.reshape(cells.shape), sides[:, selected], enabled, alpha, ratio))
    for _ in range(iterations):
        for args in pairs:
            _project(cx, position, *args)
    for *_, enabled, alpha, ratio in pairs:
        cx.release(enabled)
        cx.release(alpha)
        cx.release(ratio)
    difference = cx.binary('sub', position, initial)
    cx.issue('scale', difference, difference, 1 / timestep)
    recovered = fields['velocity'] = cx.temp(particles, 3)
    cx.issue('fill', recovered, recovered, 0.)
    for axis in range(3):
        cx.issue('copy_if', recovered.cols(axis), difference.cols(axis), dynamic)
    cx.release(difference)
    cx.release(dynamic)


def build(m, G=1):
    """Specialize (timestep, particle count, endpoints, membership, iterations)."""
    timestep, particles, endpoints, membership, iterations = m
    step = np.asarray(timestep, np.float32)
    if step.ndim or not np.isfinite(step) or step <= 0:
        raise ValueError('expected finite positive timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu'
            or any(not 0 <= int(node) < particles for node in endpoints.flat)):
        raise ValueError('expected valid tetrahedron indices (T,4)')
    if membership.ndim != 3 or membership.shape[1:] != (2, len(endpoints)) or membership.dtype != np.bool_:
        raise ValueError('expected boolean membership (C,2,T)')
    cx = conv.Context(G)
    count = len(membership)
    for name in BINDING.reads:
        rows = count if name in ('target_ratio', 'compliance', 'constraint_valid') else particles
        width = 3 if name in ('position', 'velocity', 'acceleration') else 2 if name == 'target_ratio' else 1
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name.endswith('valid') else nl.float32)
    cx.fields['predicted_position'] = cx.temp(particles, 3)
    cx.fields['multiplier'] = cx.temp(count, 1)
    emit(cx, (float(step), particles, endpoints, membership, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def ratio_kernel(position, velocity, acceleration, inv_mass, target_ratio, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((position, velocity, acceleration, inv_mass, target_ratio, compliance,
                                       valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       ratio_kernel, shapes[:inputs], (np.float32,) * 6 + (np.int32,) * 2)
