"""Resident XPBD projection of one integrated, oriented crease per environment."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.pbd.chains.pbd_curve_length.kernel import _sum_rows
from neuron_sim.pbd.core.pbd_dihedral.kernel import _predict, _recover
from neuron_sim.pbd.shape.pbd_hinge_plastic.kernel import _lift
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding

BINDING = Binding('pbd_crease_strip',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'width', 'target_turn',
                   'compliance', 'previous_angle', 'valid', 'constraint_valid', 'has_history'),
                  ('predicted_position', 'projected_position', 'recovered_velocity', 'multiplier',
                   'angle', 'target_angle', 'total_angle', 'gradient', 'active'))


class Model(NamedTuple):
    nparticle: int
    hinges: np.ndarray
    iterations: int


class CreaseStripStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    angle: np.ndarray
    target_angle: np.ndarray
    total_angle: np.ndarray
    gradient: np.ndarray
    active: np.ndarray


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _reciprocal_seed(cx, value):
    return cx.binary('recip_exact', value)


def _angles(cx, active, principal, first):
    fields = cx.fields
    material = cx.select(active, fields['width'], 0.)
    span = _sum_rows(cx, cx.binary('copy', material))
    positive = _positive(cx, span)
    safe = cx.select(positive, span, 1.)
    inverse = emit_recip(cx, safe, seed=_reciprocal_seed, steps=0)
    cx.issue('mul_rows', material, material, inverse)
    target = fields['target_angle']
    cx.issue('mul_rows', target, material, fields['target_turn'])
    _release(cx, material, span, positive, safe, inverse)
    angle = fields['angle']
    if first:
        cx.issue('copy', angle, target)
        previous = cx.select(active, fields['previous_angle'], 0.)
        cx.issue('copy_if', angle, previous, fields['has_history'])
        cx.release(previous)
    _lift(cx, principal, angle)
    cx.issue('fill', angle, angle, 0.)
    cx.issue('copy_if', angle, principal, active)
    cx.release(principal)


def _geometry(cx, hinges, active, first):
    fields = cx.fields
    origin, axis, left, right = [conv.gather_static(cx, fields['projected_position'], ids) for ids in hinges.T]
    for arm in (axis, left, right):
        cx.issue('sub', arm, arm, origin)
    cx.release(origin)
    normals = emit_cross(cx, axis, left), emit_cross(cx, right, axis)
    squares = [emit_dot3(cx, vector, vector) for vector in (axis, *normals)]
    for square in squares:
        usable = _positive(cx, square)
        cx.issue('mul', active, active, usable)
        cx.release(usable)
    length_sq, *areas = [cx.select(active, square, 1.) for square in squares]
    _release(cx, *squares)
    inverse = emit_rsqrt(cx, length_sq)
    length = cx.binary('mul', length_sq, inverse)
    cross = emit_cross(cx, *normals)
    sine = emit_dot3(cx, cross, axis)
    cx.issue('mul', sine, sine, inverse)
    cosine = emit_dot3(cx, *normals)
    _release(cx, cross, inverse)
    principal = emit_atan2(cx, sine, cosine)
    _release(cx, sine, cosine)
    _angles(cx, active, principal, first)

    cx.issue('neg', length, length)
    reciprocal = emit_recip(cx, length_sq, seed=_reciprocal_seed, steps=0)
    start = cx.binary('fill', axis, 0.)
    end = cx.binary('fill', axis, 0.)
    tips = []
    for arm, normal, area in zip((left, right), normals, areas, strict=True):
        factor = emit_div(cx, length, area, seed=_reciprocal_seed, steps=0)
        tip = _scale(cx, factor, normal)
        tips.append(tip)
        fraction = emit_dot3(cx, arm, axis)
        cx.issue('mul', fraction, fraction, reciprocal)
        _release(cx, arm, factor, normal, area)
        term = _scale(cx, fraction, tip)
        cx.issue('sub', end, end, term)
        cx.release(term)
        cx.issue('offset', fraction, fraction, -1.)
        term = _scale(cx, fraction, tip)
        cx.issue('add', start, start, term)
        _release(cx, fraction, term)
    _release(cx, length, axis, length_sq, reciprocal)
    gradient = fields['gradient']
    cx.issue('fill', gradient, gradient, 0.)
    local = (start, end, *tips)
    for vector in local:
        for component in range(3):
            column = vector.cols(component)
            masked = cx.select(active, column, 0.)
            cx.issue('copy', column, masked)
            cx.release(masked)
    for row, nodes in enumerate(hinges):
        for node, vector in zip(nodes, local, strict=True):
            dest = gradient.rows(int(node), 1)
            cx.issue('add', dest, dest, vector.rows(row, 1))
    _release(cx, *local)


def _project(cx, weights, alpha):
    fields = cx.fields
    gradient, multiplier = fields['gradient'], fields['multiplier']
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, weights)
    response = _sum_rows(cx, terms)
    movable = _positive(cx, response)
    cx.issue('add', response, response, alpha)
    denominator = cx.select(movable, response, 1.)
    error = _sum_rows(cx, cx.binary('sub', fields['angle'], fields['target_angle']))
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('add', error, error, penalty)
    cx.issue('neg', error, error)
    numerator = cx.select(movable, error, 0.)
    _release(cx, response, movable, error, penalty)
    delta = emit_div(cx, numerator, denominator)
    cx.issue('add', multiplier, multiplier, delta)
    scale = cx.binary('mul_rows', weights, delta)
    _release(cx, delta, numerator, denominator)
    correction = _scale(cx, scale, gradient)
    magnitude = cx.binary('abs', correction)
    changed = _positive(cx, magnitude)
    position = fields['projected_position']
    updated = cx.binary('add', position, correction)
    cx.issue('copy_if', position, updated, changed)
    _release(cx, scale, correction, magnitude, changed, updated)


def emit(cx, model, constants=()):
    fields = cx.fields
    dynamic = _predict(cx)
    for name in BINDING.writes[3:]:
        cx.issue('fill', fields[name], fields[name], 0.)
    if len(model.hinges):
        active = cx.binary('copy', fields['constraint_valid'])
        for indices in model.hinges.T:
            valid = conv.gather_static(cx, fields['valid'], indices)
            cx.issue('mul', active, active, valid)
            cx.release(valid)
        width = cx.select(active, fields['width'], 0.)
        positive = _positive(cx, width)
        cx.issue('mul', active, active, positive)
        _release(cx, positive, width)
        weights = cx.select(dynamic, fields['inv_mass'], 0.)
        step = fields['timestep'].cols(0)
        square = cx.binary('mul', step, step)
        alpha = emit_div(cx, fields['compliance'], square)
        cx.release(square)
        for sweep in range(model.iterations + 1):
            _geometry(cx, model.hinges, active, sweep == 0)
            if sweep < model.iterations:
                _project(cx, weights, alpha)
        total = _sum_rows(cx, cx.binary('copy', fields['angle']))
        cx.issue('copy', fields['total_angle'], total)
        cx.issue('copy', fields['active'], active)
        _release(cx, total, active, weights, alpha)
    _recover(cx, dynamic)


def build(m, G=1):
    hinges = m.hinges
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinge quadruples')
    if (hinges < 0).any() or (hinges >= m.nparticle).any():
        raise ValueError('particle index out of range')
    if not isinstance(m.iterations, (int, np.integer)) or isinstance(m.iterations, bool) or m.iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        if name in ('target_turn', 'compliance', 'multiplier', 'total_angle', 'timestep'):
            rows, width = 1, 3 if name == 'timestep' else 1
        elif name in ('width', 'previous_angle', 'constraint_valid', 'has_history', 'angle', 'target_angle', 'active'):
            rows, width = max(1, len(hinges)), 1
        else:
            rows, width = m.nparticle, 1 if name in ('valid', 'inv_mass') else 3
        integer = name in ('valid', 'constraint_valid', 'has_history', 'active')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def strip_kernel(timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
                     previous_angle, valid, constraint_valid, has_history):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
                  previous_angle, valid, constraint_valid, has_history)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       strip_kernel, shapes[:len(BINDING.reads)], (np.float32,) * 9 + (np.int32,) * 3)


def prepare(timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
            hinges, valid, constraint_valid, iterations, *, previous_angle=None, G=1):
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if position.ndim != 3 or position.shape[-1] != 3 or not position.shape == velocity.shape == acceleration.shape:
        raise ValueError('expected matching particle vectors')
    count, particles = position.shape[:2]
    program = build(Model(particles, hinges, iterations), G)
    if not inv_mass.shape == valid.shape == (count, particles) or valid.dtype != np.bool_:
        raise ValueError('expected particle masses and validity')
    if not (inv_mass[valid] >= 0).all():
        raise ValueError('expected nonnegative inverse masses')
    floats = (position, velocity, acceleration, inv_mass, target_turn, compliance)
    if any(field.dtype != np.float32 for field in floats):
        raise TypeError('expected float32 inputs')
    if any(field.shape != (count,) or not np.isfinite(field).all() for field in (target_turn, compliance)):
        raise ValueError('expected finite strip parameters')
    shape = count, len(hinges)
    if constraint_valid.shape != shape or constraint_valid.dtype != np.bool_:
        raise ValueError('expected boolean edge mask')
    enabled = constraint_valid & valid[:, hinges].all(axis=-1)
    history = previous_angle is not None
    if not history:
        previous_angle = np.zeros(shape, np.float32)
    for field in (width, previous_angle):
        if field.shape != shape or field.dtype != np.float32 or not np.isfinite(field[enabled]).all():
            raise ValueError('expected finite enabled edge parameters')
    if (width[enabled] < 0).any() or (compliance < 0).any():
        raise ValueError('negative width or compliance')
    if not len(hinges):
        width = previous_angle = np.zeros((count, 1), np.float32)
        constraint_valid = np.zeros((count, 1), bool)
    data = SimpleNamespace(nenv=count, timestep=np.full((count, 3), dt), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, width=width, target_turn=target_turn,
                           compliance=compliance, previous_angle=previous_angle, valid=valid,
                           constraint_valid=constraint_valid, has_history=np.full(width.shape, history))
    return program, data


def unpack(batches, count, particles, edges):
    vectors = (count, particles, 3)
    strip = (count,)
    slots = (count, edges)
    shapes = (vectors, vectors, vectors, strip, slots, slots, strip, vectors, slots)
    if not batches:
        return CreaseStripStep(*(np.empty(shape, np.float32) for shape in shapes[:-1]), np.empty(slots, bool))
    values = []
    for parts, shape in zip(zip(*batches, strict=True), shapes, strict=True):
        packed = np.concatenate(parts)
        flat = packed.reshape(-1, *packed.shape[2:])[:count]
        values.append(flat[:, :edges, 0] if len(shape) == 2 else flat.reshape(shape))
    return CreaseStripStep(*values[:-1], values[-1].astype(bool))


def pbd_crease_strip(timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
                     hinges, valid, constraint_valid, iterations, *, previous_angle=None):
    program, data = prepare(timestep, position, velocity, acceleration, inv_mass, width, target_turn, compliance,
                            hinges, valid, constraint_valid, iterations, previous_angle=previous_angle)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    return unpack(batches, *valid.shape, len(hinges))
