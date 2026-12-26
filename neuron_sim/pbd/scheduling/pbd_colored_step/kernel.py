"""Resident edge and area projections in static color order."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding


class ColoredStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    solved: np.ndarray


BINDING = Binding('pbd_colored_step',
                  ('timestep', 'original_position', 'initial_velocity', 'acceleration', 'inv_mass', 'valid',
                   'rest', 'constraint_valid'), (*ColoredStep._fields, 'invalid_plan'))


def _plan(endpoints, triangles, colors, nparticle, iterations):
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected a nonnegative integer iteration count')
    families = []
    count = 0
    for topology, width in ((endpoints, 2), (triangles, 3)):
        if topology.ndim != 2 or topology.shape[1] != width or topology.dtype.kind not in 'iu':
            raise ValueError('expected integer pairs and triples')
        for row in topology:
            if len(set(row)) != width or min(row) < 0 or max(row) >= nparticle:
                raise ValueError('expected distinct in-range particle indices')
        families.append((count, topology))
        count += len(topology)
    if colors.shape != (count,) or colors.dtype.kind not in 'iu' or (colors < 0).any():
        raise ValueError('expected one nonnegative integer color per constraint')
    groups = []
    for color in np.unique(colors):
        group = []
        for offset, topology in families:
            ids = np.flatnonzero(colors[offset:offset + len(topology)] == color)
            if len(ids):
                group.append((ids + offset, topology[ids]))
        groups.append(group)
    return groups, iterations


def _predict(cx):
    fields = cx.fields
    mass = fields['inv_mass']
    zero = cx.binary('fill', mass, 0.)
    moving = cx.binary('greater', mass, zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], moving, 0.)
    cx.release(moving)
    target = fields['predicted_position']
    cx.issue('fill', target, target, 0.)
    work = cx.binary('mul_rows', fields['acceleration'], fields['timestep'])
    cx.issue('add', work, work, fields['initial_velocity'])
    cx.issue('mul_rows', work, work, fields['timestep'])
    cx.issue('add', work, work, fields['original_position'])
    for axis in range(3):
        cx.issue('copy_if', target.cols(axis), fields['original_position'].cols(axis), fields['valid'])
        cx.issue('copy_if', target.cols(axis), work.cols(axis), dynamic)
    cx.release(work)
    cx.issue('copy', fields['position'], target)
    return dynamic


def _enabled(cx, groups, dynamic):
    fields = cx.fields
    enabled = cx.binary('copy', fields['constraint_valid'])
    invalid = fields['invalid_plan']
    cx.issue('fill', invalid, invalid, 0)
    one = cx.temp(1, 1, nl.int32)
    cx.issue('fill', one, one, 1)
    for group in groups:
        writers = {}
        for slots, nodes in group:
            active = conv.gather_static(cx, enabled, slots)
            for indices in nodes.T:
                valid = conv.gather_static(cx, fields['valid'], indices)
                cx.issue('mul', active, active, valid)
                cx.release(valid)
            conv.scatter_static(cx, enabled, slots, active)
            cx.release(active)
            for slot, row in zip(slots, nodes, strict=True):
                for node in row:
                    writers.setdefault(int(node), []).append(int(slot))
        for node, slots in writers.items():
            if len(slots) < 2:
                continue
            count = cx.binary('copy', enabled.rows(slots[0], 1))
            for slot in slots[1:]:
                cx.issue('add', count, count, enabled.rows(slot, 1))
            conflict = cx.binary('greater', count, one)
            cx.release(count)
            cx.issue('mul', conflict, conflict, dynamic.rows(node, 1))
            cx.issue('copy_if', invalid, one, conflict)
            cx.release(conflict)
    rest = fields['rest']
    good = cx.binary('ge', rest, 0.)
    finite = cx.binary('lt', rest, float('inf'))
    cx.issue('mul', good, good, finite)
    cx.release(finite)
    bad = cx.binary('greater', enabled, good)
    cx.release(good)
    cx.issue('fill', one, one, 2)
    for slot in range(rest.shape[0]):
        cx.issue('copy_if', invalid, one, bad.rows(slot, 1))
    cx.release(bad)
    cx.release(one)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    for slot in range(rest.shape[0]):
        cx.issue('copy_if', enabled.rows(slot, 1), zero, invalid)
    cx.release(zero)
    return enabled


def _geometry(cx, points, weights):
    base = cx.binary('sub', points[1], points[0])
    if len(points) == 2:
        length = _normalize(cx, base)
        return length, (cx.binary('neg', base), base), cx.binary('add', *weights)
    tip = cx.binary('sub', points[2], points[0])
    normal = emit_cross(cx, base, tip)
    area = _normalize(cx, normal)
    cx.issue('scale', area, area, 0.5)
    cx.issue('neg', base, base)
    gradients = []
    response = cx.binary('fill', area, 0.)
    for edge, weight in zip((cx.binary('sub', points[1], points[2]), tip, base), weights, strict=True):
        gradient = emit_cross(cx, edge, normal)
        cx.release(edge)
        cx.issue('scale', gradient, gradient, 0.5)
        gradients.append(gradient)
        term = emit_dot3(cx, gradient, gradient)
        cx.issue('mul', term, term, weight)
        cx.issue('add', response, response, term)
        cx.release(term)
    cx.release(normal)
    return area, gradients, response


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _project(cx, slots, nodes, enabled, dynamic):
    fields = cx.fields
    points = [conv.gather_static(cx, fields['position'], indices) for indices in nodes.T]
    weights = [conv.gather_static(cx, fields['inv_mass'], indices) for indices in nodes.T]
    value, gradients, response = _geometry(cx, points, weights)
    solved = conv.gather_static(cx, enabled, slots)
    zero = cx.binary('fill', value, 0.)
    for quantity in (value, response):
        positive = cx.binary('greater', quantity, zero)
        cx.issue('mul', solved, solved, positive)
        cx.release(positive)
    cx.release(zero)
    conv.scatter_static(cx, fields['solved'], slots, solved)
    safe = cx.select(solved, response, 1.)
    cx.release(response)
    residual = conv.gather_static(cx, fields['rest'], slots)
    cx.issue('sub', residual, residual, value)
    cx.release(value)
    numerator = cx.select(solved, residual, 0.)
    cx.release(residual)
    change = emit_div(cx, numerator, safe, seed=_vector_recip, steps=0)
    cx.release(numerator)
    cx.release(safe)
    conv.scatter_add_static(cx, fields['multiplier'], slots, change)
    pending = []
    for indices, point, weight, gradient in zip(nodes.T, points, weights, gradients, strict=True):
        writable = conv.gather_static(cx, dynamic, indices)
        cx.issue('mul', writable, writable, solved)
        cx.issue('mul', weight, weight, change)
        for axis in range(3):
            cx.issue('mul', gradient.cols(axis), gradient.cols(axis), weight)
        cx.issue('add', point, point, gradient)
        cx.release(weight)
        cx.release(gradient)
        pending.append((indices, point, writable))
    cx.release(solved)
    cx.release(change)
    return pending


def emit(cx, model, constants):
    groups, iterations = model
    fields = cx.fields
    dynamic = _predict(cx)
    enabled = _enabled(cx, groups, dynamic)
    for field in ('multiplier', 'solved'):
        cx.issue('fill', fields[field], fields[field], 0)
    for _ in range(iterations):
        for group in groups:
            pending = []
            for slots, nodes in group:
                pending.extend(_project(cx, slots, nodes, enabled, dynamic))
            for indices, updated, mask in pending:
                for packed, node, length in conv._runs(indices):
                    target = fields['position'].rows(node, length)
                    for axis in range(3):
                        cx.issue('copy_if', target.cols(axis), updated.rows(packed, length).cols(axis),
                                 mask.rows(packed, length))
                cx.release(updated)
                cx.release(mask)
    cx.release(enabled)
    displacement = cx.binary('sub', fields['position'], fields['original_position'])
    step = cx.binary('fill', displacement, 1.)
    cx.issue('mul_rows', step, step, fields['timestep'])
    speed = emit_div(cx, displacement, step, seed=_vector_recip, steps=0)
    cx.release(displacement)
    cx.release(step)
    velocity = fields['velocity']
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), speed.cols(axis), dynamic)
    cx.release(speed)
    cx.release(dynamic)


def build(endpoints, triangles, colors, nparticle, iterations, G=1):
    plan = _plan(endpoints, triangles, colors, nparticle, iterations)
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = nparticle
        if name in ('timestep', 'invalid_plan'):
            rows = 1
        elif name in ('rest', 'constraint_valid', 'multiplier', 'solved'):
            rows = max(1, len(colors))
        mask = name in ('valid', 'constraint_valid', 'solved', 'invalid_plan')
        width = 1 if mask or name in ('inv_mass', 'rest', 'multiplier') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, plan, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def colored_kernel(timestep, original_position, initial_velocity, acceleration, inv_mass, valid, rest,
                       constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, original_position, initial_velocity, acceleration, inv_mass,
                                       valid, rest, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       colored_kernel, shapes[:inputs], (np.float32,) * 5 + (np.int32, np.float32, np.int32))


def bind(timestep, position, velocity, acceleration, inv_mass, valid, rest_length, rest_area, constraint_valid):
    nenv = len(position)
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim or not np.isfinite(timestep) or timestep <= 0:
        raise ValueError('expected a finite positive timestep')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching particle vectors')
    if inv_mass.shape != position.shape[:2] or valid.shape != inv_mass.shape or valid.dtype != np.bool_:
        raise ValueError('expected particle masses and boolean validity')
    if any(field.dtype != np.float32 for field in (position, velocity, acceleration, inv_mass, rest_length, rest_area)):
        raise TypeError('expected float32 inputs')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse mass')
    rest = np.concatenate((rest_length, rest_area), axis=1)
    if constraint_valid.shape != rest.shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected per-constraint boolean validity')
    if not rest.shape[1]:
        rest = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    return SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(timestep, (nenv, 3)), original_position=position,
                           initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass, valid=valid,
                           rest=rest, constraint_valid=constraint_valid)


def unpack(batches, nenv, count):
    arrays = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True)]
    if (arrays[5] == 2).any():
        raise ValueError('active constraints require finite nonnegative rest values')
    if arrays[5].any():
        raise ValueError('conflicting writable particle in color group')
    return ColoredStep(*arrays[:3], arrays[3][:, :count, 0], arrays[4][:, :count, 0].astype(bool))


def pbd_colored_step(timestep, position, velocity, acceleration, inv_mass, valid, endpoints, rest_length,
                     triangles, rest_area, colors, constraint_valid, iterations) -> ColoredStep:
    """Launch the standalone float32 kernel and decode per-environment plan errors."""
    if rest_length.shape != (len(position), len(endpoints)) or rest_area.shape != (len(position), len(triangles)):
        raise ValueError('expected per-environment rest values')
    data = bind(timestep, position, velocity, acceleration, inv_mass, valid, rest_length, rest_area, constraint_valid)
    if not data.nenv or not valid.shape[1]:
        _plan(endpoints, triangles, colors, valid.shape[1], iterations)
        return ColoredStep(position.copy(), position.copy(), velocity.copy(),
                           np.zeros(constraint_valid.shape, np.float32), np.zeros_like(constraint_valid))
    program = build(endpoints, triangles, colors, valid.shape[1], iterations)
    return unpack([program.simulate_batch(*args) for args in program.batches(data)], data.nenv, len(colors))
