"""Resident sequential XPBD projection with reversible thermal targets."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding


class ThermalStep(NamedTuple):
    rest_length: np.ndarray
    effective_length: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    reaction: np.ndarray


class Model(NamedTuple):
    particles: int
    endpoints: tuple[tuple[int, int], ...]
    iterations: int


BINDING = Binding('pbd_thermal_strain',
                  ('timestep', 'original_position', 'predicted_position', 'inv_mass', 'temperature',
                   'original_length', 'permanent_length', 'reference_temperature', 'expansion', 'compliance',
                   'valid', 'constraint_valid'), ThermalStep._fields)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, tile: ctx.binary('recip_exact', tile), steps=0)


def _targets(cx, pairs, mass, inv_dt2):
    fields = cx.fields
    left, right = zip(*pairs, strict=True)
    active = cx.binary('copy', fields['constraint_valid'])
    total = cx.binary('fill', active, 0.)
    mean = cx.binary('fill', active, 0.)
    half = cx.binary('scale', fields['temperature'], .5)
    valid = cx.binary('copy', fields['valid'])
    for indices in (left, right):
        for source, dest, op in ((valid, active, 'mul'), (mass, total, 'add'), (half, mean, 'add')):
            values = conv.gather_static(cx, source, indices)
            cx.issue(op, dest, dest, values)
            cx.release(values)
    _math._release(cx, half, valid)
    cx.issue('sub', mean, mean, fields['reference_temperature'])
    cx.issue('mul', mean, mean, fields['expansion'])
    cx.issue('mul', mean, mean, fields['original_length'])
    cx.issue('add', mean, mean, fields['permanent_length'])
    cx.issue('copy', fields['rest_length'], fields['permanent_length'])
    cx.issue('copy', fields['effective_length'], fields['permanent_length'])
    cx.issue('copy_if', fields['effective_length'], mean, active)
    cx.release(mean)
    alpha = cx.select(active, fields['compliance'], 0.)
    cx.issue('mul_rows', alpha, alpha, inv_dt2)
    cx.issue('add', total, total, alpha)
    zero = cx.binary('fill', total, 0.)
    positive = cx.binary('greater', total, zero)
    cx.issue('mul', active, active, positive)
    safe = cx.select(active, total, 1.)
    inverse = _inverse(cx, safe)
    _math._release(cx, safe, zero, total, positive)
    return active, alpha, inverse


def _project(cx, edge, pair, mass, dynamic, active, alpha, inverse, inv_dt2):
    fields = cx.fields
    points = fields['position']
    left, right = pair
    direction = cx.binary('sub', points.rows(left, 1), points.rows(right, 1))
    distance = pbd_distance._normalize(cx, direction)
    zero = cx.binary('fill', distance, 0.)
    solve = cx.binary('greater', distance, zero)
    cx.release(zero)
    cx.issue('mul', solve, solve, active.rows(edge, 1))
    multiplier = fields['multiplier'].rows(edge, 1)
    residual = cx.binary('mul', alpha.rows(edge, 1), multiplier)
    cx.issue('sub', distance, fields['effective_length'].rows(edge, 1), distance)
    cx.issue('sub', distance, distance, residual)
    cx.issue('mul', distance, distance, inverse.rows(edge, 1))
    change = cx.select(solve, distance, 0.)
    cx.issue('add', multiplier, multiplier, change)
    correction = _math._scale(cx, change, direction)
    _math._release(cx, distance, residual, change, direction)
    force = _math._scale(cx, inv_dt2, correction)
    for node, motion_op, force_op in ((left, 'add', 'sub'), (right, 'sub', 'add')):
        point = points.rows(node, 1)
        reaction = fields['reaction'].rows(node, 1)
        moving = dynamic.rows(node, 1)
        update = _math._scale(cx, mass.rows(node, 1), correction)
        cx.issue(motion_op, update, point, update)
        support = cx.binary(force_op, reaction, force)
        free = cx.binary('mul', solve, moving)
        fixed = cx.binary('sub', solve, free)
        for axis in range(3):
            cx.issue('copy_if', point.cols(axis), update.cols(axis), free)
            cx.issue('copy_if', reaction.cols(axis), support.cols(axis), fixed)
        _math._release(cx, update, support, free, fixed)
    _math._release(cx, solve, correction, force)


def emit(cx, model, constants):
    fields = cx.fields
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    cx.release(zero)
    for name in ('position', 'reaction', 'multiplier'):
        cx.issue('fill', fields[name], fields[name], 0.)
    for axis in range(3):
        point = fields['position'].cols(axis)
        cx.issue('copy_if', point, fields['original_position'].cols(axis), fields['valid'])
        cx.issue('copy_if', point, fields['predicted_position'].cols(axis), dynamic)
    dt = fields['timestep'].cols(0)
    dt2 = cx.binary('mul', dt, dt)
    inv_dt2 = _inverse(cx, dt2)
    cx.release(dt2)
    active, alpha, inverse = _targets(cx, model.endpoints, mass, inv_dt2)
    for _ in range(model.iterations):
        for edge, pair in enumerate(model.endpoints):
            _project(cx, edge, pair, mass, dynamic, active, alpha, inverse, inv_dt2)
    _math._release(cx, mass, dynamic, active, alpha, inverse, inv_dt2)
    previous = cx.fields
    cx.fields = dict(fields, projected_position=fields['position'])
    pbd_velocity_recovery.emit(cx, model.particles, ())
    cx.fields = previous


def build(m, G=1):
    """Specialize the edge order and round count, not the material or temperature."""
    cx = conv.Context(G)
    nodes, edges = m.particles, len(m.endpoints)
    vector, scalar, material = (nodes, 3), (nodes, 1), (edges, 1)
    inputs = ((1, 3), vector, vector, scalar, scalar) + (material,) * 5 + (scalar, material)
    outputs = (material, material, vector, vector, material, vector)
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def thermal_kernel(timestep, position, predicted, mass, temperature, original, permanent, reference,
                       expansion, compliance, valid, enabled):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, predicted, mass, temperature, original, permanent,
                                       reference, expansion, compliance, valid, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in indices:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       thermal_kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,) * 2)


def prepare(timestep, position, predicted_position, inv_mass, temperature, original_length, rest_length,
            reference_temperature, expansion, compliance, endpoints, valid, constraint_valid, iterations):
    """Validate inputs and pad empty topologies with an inactive row."""
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected finite positive scalar timestep')
    if position.ndim != 3 or position.shape[2] != 3 or predicted_position.shape != position.shape:
        raise ValueError('expected matching (E,P,3) positions')
    envs, nodes = position.shape[:2]
    if any(field.shape != (envs, nodes) for field in (temperature, inv_mass, valid)):
        raise ValueError('expected (E,P) particle fields')
    if (endpoints.ndim != 2 or endpoints.shape[1] != 2 or endpoints.dtype.kind not in 'iu'
            or (endpoints < 0).any() or (endpoints >= nodes).any()):
        raise ValueError('expected in-range integer endpoint pairs')
    materials = (original_length, rest_length, reference_temperature, expansion, compliance)
    if any(field.shape != (envs, len(endpoints)) for field in (*materials, constraint_valid)):
        raise ValueError('expected (E,C) edge fields')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    if any(field.dtype != np.float32 for field in (position, predicted_position, temperature, inv_mass, *materials)):
        raise TypeError('expected float32 inputs')
    if (not np.isfinite(position[valid]).all() or not np.isfinite(predicted_position[valid & (inv_mass > 0)]).all()
            or not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any()):
        raise ValueError('invalid particle state')
    active = constraint_valid & valid[:, endpoints].all(axis=2)
    for length in (original_length, rest_length):
        if not (np.isfinite(length[active]) & (length[active] > 0)).all():
            raise ValueError('active lengths must be finite and positive')
    if not (np.isfinite(compliance[active]) & (compliance[active] >= 0)).all():
        raise ValueError('expected finite nonnegative active compliance')
    if not len(endpoints):
        endpoints = np.zeros((1, 2), np.int32)
        materials = (np.zeros((envs, 1), np.float32),) * 5
        constraint_valid = np.zeros((envs, 1), bool)
        if not nodes:
            position = predicted_position = np.zeros((envs, 1, 3), np.float32)
            temperature = inv_mass = np.zeros((envs, 1), np.float32)
            valid = np.zeros((envs, 1), bool)
    model = Model(max(nodes, 1), tuple(map(tuple, endpoints.tolist())), int(iterations))
    arrays = (np.broadcast_to(dt, (envs, 3)), position, predicted_position, inv_mass, temperature,
              *materials, valid, constraint_valid)
    return model, SimpleNamespace(nenv=envs, **dict(zip(BINDING.reads, arrays, strict=True)))


def pbd_thermal_strain(timestep, position, predicted_position, inv_mass, temperature, original_length, rest_length,
                       reference_temperature, expansion, compliance, endpoints, valid, constraint_valid, iterations):
    model, data = prepare(timestep, position, predicted_position, inv_mass, temperature, original_length, rest_length,
                          reference_temperature, expansion, compliance, endpoints, valid, constraint_valid, iterations)
    templates = (rest_length, rest_length, position, position, rest_length, position)
    if not data.nenv:
        return ThermalStep(*(np.empty_like(array) for array in templates))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    result = ThermalStep(*(np.concatenate(parts)[:data.nenv, 0, :array.shape[1]].reshape(array.shape)
                           for parts, array in zip(zip(*batches, strict=True), templates, strict=True)))
    lengths = result.effective_length[constraint_valid & valid[:, endpoints].all(axis=2)]
    if not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError('active lengths must be finite and positive')
    return result
