"""Resident XPBD projection of ordered, overlapping tetrahedral regions."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

BINDING = Binding('pbd_region_volume',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_volume',
                   'compliance', 'valid', 'constraint_valid'),
                  ('predicted_position', 'position', 'velocity', 'multiplier'))


def _sum_rows(cx, values):
    result = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', result, result, values.rows(row, 1))
    cx.release(values)
    return result


def _geometry(cx, points, cells):
    origin, second, third, fourth = [conv.gather_static(cx, points, indices) for indices in cells.T]
    for edge in (second, third, fourth):
        cx.issue('sub', edge, edge, origin)
    cx.release(origin)
    normal = emit_cross(cx, third, fourth)
    volume = _sum_rows(cx, emit_dot3(cx, second, normal))
    cx.issue('scale', volume, volume, 1 / 6)
    side3 = emit_cross(cx, fourth, second)
    side4 = emit_cross(cx, second, third)
    for edge in (second, third, fourth):
        cx.release(edge)
    first = cx.binary('add', normal, side3)
    cx.issue('add', first, first, side4)
    cx.issue('neg', first, first)
    gradient = cx.binary('fill', points, 0.)
    for indices, part in zip(cells.T, (first, normal, side3, side4), strict=True):
        conv.scatter_add_static(cx, gradient, indices, part)
        cx.release(part)
    cx.issue('scale', gradient, gradient, 1 / 6)
    return volume, gradient


def _project(cx, region, nodes, cells, enabled, weights, alpha):
    fields = cx.fields
    points = conv.gather_static(cx, fields['projected_position'], nodes)
    volume, gradient = _geometry(cx, points, cells)
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, weights)
    response = _sum_rows(cx, terms)
    zero = cx.binary('fill', response, 0.)
    active = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('mul', active, active, enabled)
    multiplier = fields['multiplier'].rows(region, 1)
    residual = cx.binary('sub', fields['rest_volume'].rows(region, 1), volume)
    cx.issue('mul', volume, alpha, multiplier)
    cx.issue('sub', residual, residual, volume)
    cx.release(volume)
    cx.issue('add', response, response, alpha)
    numerator = cx.select(active, residual, 0.)
    denominator = cx.select(active, response, 1.)
    for tile in (active, response, residual):
        cx.release(tile)
    change = emit_div(cx, numerator, denominator)
    cx.release(numerator)
    cx.release(denominator)
    cx.issue('add', multiplier, multiplier, change)
    scale = cx.binary('mul_rows', weights, change)
    cx.release(change)
    moving = cx.binary('abs', scale)
    for axis in range(3):
        delta = gradient.cols(axis)
        cx.issue('mul', delta, delta, scale)
        cx.issue('add', delta, points.cols(axis), delta)
        cx.issue('copy_if', points.cols(axis), delta, moving)
    conv.scatter_static(cx, fields['projected_position'], nodes, points)
    for tile in (points, gradient, scale, moving):
        cx.release(tile)


def emit(cx, model, constants):
    regions, iterations = model
    fields = cx.fields
    step, mass, valid = fields['timestep'], fields['inv_mass'], fields['valid']
    predicted = fields['predicted_position']
    fixed = cx.binary('le', mass, 0.)
    work = cx.binary('mul_rows', fields['acceleration'], step)
    cx.issue('add', work, fields['velocity'], work)
    cx.issue('mul_rows', work, work, step)
    cx.issue('add', work, fields['position'], work)
    cx.issue('fill', predicted, predicted, 0.)
    for axis in range(3):
        cx.issue('copy_if', work.cols(axis), fields['position'].cols(axis), fixed)
        cx.issue('copy_if', predicted.cols(axis), work.cols(axis), valid)
    cx.release(work)
    cx.release(fixed)
    cx.issue('copy', fields['projected_position'], predicted)
    cx.issue('fill', fields['multiplier'], fields['multiplier'], 0.)
    if iterations and regions:
        dt2 = cx.binary('mul', step.cols(0), step.cols(0))
        divisor = cx.binary('fill', fields['compliance'], 1.)
        cx.issue('mul_rows', divisor, divisor, dt2)
        cx.release(dt2)
        compliance = cx.select(fields['constraint_valid'], fields['compliance'], 0.)
        alpha = emit_div(cx, compliance, divisor)
        cx.release(compliance)
        cx.release(divisor)
        valid_mass = cx.select(valid, mass, 0.)
        prepared = []
        for region, nodes, cells in regions:
            enabled = cx.temp(1, 1)
            cx.issue('fill', enabled, enabled, 1.)
            for mask in (fields['constraint_valid'].rows(region, 1), *(valid.rows(node, 1) for node in nodes)):
                updated = cx.select(mask, enabled, 0.)
                cx.release(enabled)
                enabled = updated
            weights = conv.gather_static(cx, valid_mass, nodes)
            prepared.append((region, nodes, cells, enabled, weights, alpha.rows(region, 1)))
        cx.release(valid_mass)
        for _ in range(iterations):
            for args in prepared:
                _project(cx, *args)
        for _, _, _, enabled, weights, _ in prepared:
            cx.release(enabled)
            cx.release(weights)
        cx.release(alpha)
    pbd_velocity_recovery.emit(cx, None, ())


def build(endpoints, membership, nparticle, iterations, G=1):
    """Specialize topology and round count; timestep is replicated across xyz."""
    endpoints, membership = np.asarray(endpoints), np.asarray(membership)
    if (endpoints.ndim != 2 or endpoints.shape[1] != 4 or endpoints.dtype.kind not in 'iu'
            or np.any(endpoints < 0) or np.any(endpoints >= nparticle)):
        raise ValueError('expected valid tetrahedron indices (T,4)')
    if membership.ndim != 2 or membership.shape[1] != len(endpoints) or membership.dtype != np.bool_:
        raise ValueError('expected boolean membership (R,T)')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    regions = []
    for region, members in enumerate(membership):
        if members.any():
            nodes, local = np.unique(endpoints[members], return_inverse=True)
            regions.append((region, nodes.tolist(), local.reshape(-1, 4)))
    cx = conv.Context(G)
    fields = cx.fields
    for name in BINDING.reads:
        rows = len(membership) if name in ('rest_volume', 'compliance', 'constraint_valid') else nparticle
        width = 3 if name in ('timestep', 'position', 'velocity', 'acceleration') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        fields[name] = cx.temp(1 if name == 'timestep' else rows, width, dtype)
    fields['original_position'] = fields['position']
    fields['predicted_position'] = cx.temp(nparticle, 3)
    fields['projected_position'] = cx.temp(nparticle, 3)
    fields['multiplier'] = cx.temp(len(membership), 1)
    emit(cx, (regions, iterations), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    names = ('predicted_position', 'projected_position', 'velocity', 'multiplier')
    outputs = tuple(fields[name].slot for name in names)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def region_volume(timestep, position, velocity, acceleration, inv_mass, rest_volume, compliance,
                      valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, rest_volume,
                                       compliance, valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       region_volume, shapes[:inputs], (np.float32,) * 7 + (np.int32,) * 2)
