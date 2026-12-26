"""Ordered unilateral XPBD sweeps against prescribed translating planes."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pbd_moving_boundary',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'valid',
                   'plane_point', 'normal', 'plane_velocity', 'compliance', 'friction', 'constraint_valid'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'gap', 'multiplier',
                   'tangent_multiplier', 'boundary_reaction', 'active', 'dynamic'))


def _masked(cx, vector, mask):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _scale(cx, vector, factor):
    result = cx.temp(*vector.shape)
    for axis in range(3):
        cx.issue('mul', result.cols(axis), vector.cols(axis), factor)
    return result


def _gap(cx, point, end, unit):
    offset = cx.binary('sub', point, end)
    gap = emit_dot3(cx, offset, unit)
    cx.release(offset)
    return gap


def _friction(cx, point, start, travel, unit, tangent, radius, mass):
    relative = cx.binary('sub', point, start)
    cx.issue('sub', relative, relative, travel)
    normal_speed = emit_dot3(cx, relative, unit)
    normal_part = _scale(cx, unit, normal_speed)
    cx.release(normal_speed)
    cx.issue('sub', relative, relative, normal_part)
    cx.release(normal_part)
    candidate = _scale(cx, relative, mass)
    cx.release(relative)
    cx.issue('sub', candidate, tangent, candidate)
    zero = cx.binary('fill', radius, 0.)
    drag = cx.binary('greater', radius, zero)
    cx.release(zero)
    trial = _masked(cx, candidate, drag)
    cx.release(drag)
    cx.release(candidate)
    direction = cx.binary('copy', trial)
    length = _normalize(cx, direction)
    outside = cx.binary('greater', length, radius)
    cx.release(length)
    clipped = _scale(cx, direction, radius)
    cx.release(direction)
    for axis in range(3):
        cx.issue('copy_if', trial.cols(axis), clipped.cols(axis), outside)
    cx.release(clipped)
    cx.release(outside)
    return trial


def _project(cx, point, start, end, travel, unit, weight, mass, alpha, inverse, friction, load, tangent):
    gap = _gap(cx, point, end, unit)
    update = cx.binary('mul', alpha, load)
    cx.issue('add', update, gap, update)
    cx.release(gap)
    cx.issue('mul', update, update, inverse)
    cx.issue('sub', update, load, update)
    zero = cx.binary('fill', update, 0.)
    positive = cx.binary('greater', update, zero)
    cx.release(zero)
    new = cx.select(positive, update, 0.)
    cx.release(positive)
    cx.release(update)
    radius = cx.binary('mul', friction, new)
    trial = _friction(cx, point, start, travel, unit, tangent, radius, mass)
    cx.release(radius)
    responding = cx.binary('add', load, new)
    delta = cx.binary('sub', new, load)
    cx.issue('copy', load, new)
    cx.release(new)
    change = _scale(cx, unit, delta)
    cx.release(delta)
    cx.issue('sub', tangent, trial, tangent)
    cx.issue('add', change, change, tangent)
    cx.issue('copy', tangent, trial)
    cx.release(trial)
    step = _scale(cx, change, weight)
    cx.release(change)
    cx.issue('add', step, point, step)
    for axis in range(3):
        cx.issue('copy_if', point.cols(axis), step.cols(axis), responding)
    cx.release(step)
    cx.release(responding)


def _planes(cx, nodes, iterations, movable):
    fields = cx.fields
    active, dynamic = fields['active'], fields['dynamic']
    for name in ('active', 'dynamic', 'multiplier', 'tangent_multiplier'):
        cx.issue('fill', fields[name], fields[name], 0)
    for slot, node in enumerate(nodes):
        enabled = fields['constraint_valid'].rows(slot, 1)
        cx.issue('copy_if', active.rows(slot, 1), enabled, fields['valid'].rows(node, 1))
        cx.issue('copy_if', dynamic.rows(slot, 1), active.rows(slot, 1), movable.rows(node, 1))

    unit = _masked(cx, fields['normal'], active)
    cx.release(_normalize(cx, unit))
    travel = _masked(cx, fields['plane_velocity'], active)
    cx.issue('mul_rows', travel, travel, fields['timestep'])
    end = _masked(cx, fields['plane_point'], active)
    cx.issue('add', end, end, travel)
    dt = fields['timestep'].cols(0)
    square = cx.binary('mul', dt, dt)
    inv_dt2 = emit_recip(cx, square)
    cx.release(square)
    alpha = cx.select(dynamic, fields['compliance'], 0.)
    cx.issue('mul_rows', alpha, alpha, inv_dt2)
    friction = cx.select(dynamic, fields['friction'], 0.)
    gathered = conv.gather_static(cx, fields['inv_mass'], nodes)
    weight = cx.select(dynamic, gathered, 1.)
    cx.release(gathered)
    mass = emit_recip(cx, weight)
    divisor = cx.binary('add', weight, alpha)
    reciprocal = emit_recip(cx, divisor)
    cx.release(divisor)
    inverse = cx.select(dynamic, reciprocal, 0.)
    cx.release(reciprocal)
    projected = fields['projected_position']
    load, tangent = fields['multiplier'], fields['tangent_multiplier']
    planes = (end, travel, unit, weight, mass, alpha, inverse, friction, load, tangent)
    for _ in range(iterations):
        for slot, node in enumerate(nodes):
            _project(cx, projected.rows(node, 1), fields['position'].rows(node, 1),
                     *(tile.rows(slot, 1) for tile in planes))
    for tile in (travel, weight, mass, alpha, inverse, friction):
        cx.release(tile)
    final = conv.gather_static(cx, projected, nodes)
    gap = _gap(cx, final, end, unit)
    cx.release(final)
    cx.release(end)
    cx.issue('fill', fields['gap'], fields['gap'], 0.)
    cx.issue('copy_if', fields['gap'], gap, active)
    cx.release(gap)
    force = _scale(cx, unit, load)
    cx.release(unit)
    cx.issue('add', force, force, tangent)
    cx.issue('neg', inv_dt2, inv_dt2)
    for axis in range(3):
        component = force.cols(axis)
        cx.issue('mul_rows', component, component, inv_dt2)
        dest = fields['boundary_reaction'].cols(axis)
        cx.issue('fill', dest, dest, 0.)
        cx.issue('copy_if', dest, component, load)
    cx.release(force)
    cx.release(inv_dt2)


def emit(cx, model, constants):
    nodes, iterations = model
    fields = cx.fields
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    positive = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    movable = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    step = _masked(cx, fields['acceleration'], movable)
    speed = _masked(cx, fields['velocity'], movable)
    cx.issue('mul_rows', step, step, fields['timestep'])
    cx.issue('add', step, speed, step)
    cx.release(speed)
    cx.issue('mul_rows', step, step, fields['timestep'])
    prediction = fields['predicted_position']
    original = _masked(cx, fields['position'], fields['valid'])
    cx.issue('copy', prediction, original)
    cx.issue('add', step, original, step)
    cx.release(original)
    for axis in range(3):
        cx.issue('copy_if', prediction.cols(axis), step.cols(axis), movable)
    cx.release(step)
    cx.issue('copy', fields['projected_position'], prediction)
    if nodes:
        _planes(cx, nodes, iterations, movable)
    cx.release(movable)
    cx.fields = dict(fields, original_position=fields['position'], velocity=fields['recovered_velocity'])
    pbd_velocity_recovery.emit(cx, model, constants)
    cx.fields = fields


def build(nodes, nparticle, iterations, G=1):
    """Specialize only the shared slot order, particle count and sweep count."""
    indices = np.asarray(nodes)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in 'iu'):
        raise ValueError('expected integer node indices')
    if nparticle <= 0 or any(not 0 <= int(node) < nparticle for node in indices):
        raise ValueError('node outside particle range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    reads = BINDING.reads if indices.size else BINDING.reads[:6]
    writes = BINDING.writes if indices.size else BINDING.writes[:3]
    bits = ('valid', 'constraint_valid', 'active', 'dynamic')
    scalars = (*bits, 'inv_mass', 'compliance', 'friction', 'gap', 'multiplier')
    for name in (*reads, *writes):
        rows = len(indices) if name in BINDING.reads[6:] + BINDING.writes[3:] else nparticle
        cx.fields[name] = cx.temp(1 if name == 'timestep' else rows, 1 if name in scalars else 3,
                                  nl.int32 if name in bits else nl.float32)
    emit(cx, (tuple(map(int, indices)), int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(writes)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, valid, plane_point=None, normal=None,
               plane_velocity=None, compliance=None, friction=None, constraint_valid=None):
        inputs = (timestep, position, velocity, acceleration, inv_mass, valid, plane_point, normal,
                  plane_velocity, compliance, friction, constraint_valid)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(reads)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(reads)], tuple(np.int32 if name in bits else np.float32 for name in reads),
                       reads, writes)
