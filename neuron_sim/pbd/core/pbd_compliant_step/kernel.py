"""Fused float32 compliant distance steps with static, ordered endpoints."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.pbd.core.pbd_distance.kernel import _normalize
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('pbd_compliant_step',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'rest_length', 'compliance',
                   'valid', 'constraint_valid'), ('predicted_position', 'position', 'velocity', 'multiplier'))


class CompliantStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


def _vector_recip(cx, value):
    return cx.binary('recip_exact', value)


def _coefficients(cx, pairs, step):
    fields = cx.fields
    weights = [conv.gather_static(cx, fields['inv_mass'], indices) for indices in pairs.T]
    total = cx.binary('add', *weights)
    for weight in weights:
        cx.release(weight)
    zero = cx.binary('fill', total, 0.)
    enabled = cx.binary('greater', total, zero)
    cx.release(zero)
    for indices in pairs.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    active = cx.select(fields['constraint_valid'], enabled, 0.)
    cx.release(enabled)
    compliance = cx.select(active, fields['compliance'], 0.)
    square = cx.binary('mul', step, step)
    divisor = cx.binary('fill', total, 1.)
    cx.issue('mul_rows', divisor, divisor, square)
    cx.release(square)
    alpha = emit_div(cx, compliance, divisor, seed=_vector_recip, steps=0)
    cx.release(divisor)
    cx.release(compliance)
    cx.issue('add', total, total, alpha)
    safe = cx.select(active, total, 1.)
    cx.release(total)
    inverse = emit_recip(cx, safe, seed=_vector_recip, steps=0)
    cx.release(safe)
    return active, alpha, inverse


def _direction(cx, delta):
    """Keep one-dimensional projections exact, including edges at rest."""
    magnitude = cx.binary('abs', delta)
    zero = cx.binary('fill', delta, 0.)
    positive = cx.binary('greater', delta, zero)
    negative = cx.binary('greater', zero, delta)
    cx.release(zero)
    nonzero = cx.binary('add', positive, negative)
    cx.issue('sub', positive, positive, negative)
    cx.release(negative)
    count = cx.temp(1, 1)
    cx.issue('sum_cols', count, nonzero)
    cx.release(nonzero)
    axial = cx.binary('le', count, 1.)
    cx.issue('sum_cols', count, magnitude)
    cx.release(magnitude)
    finite = cx.binary('lt', count, float('inf'))
    cx.issue('mul', axial, axial, finite)
    cx.release(finite)
    length = _normalize(cx, delta)
    cx.issue('copy_if', length, count, axial)
    cx.release(count)
    for axis in range(3):
        cx.issue('copy_if', delta.cols(axis), positive.cols(axis), axial)
    cx.release(positive)
    cx.release(axial)
    return length


def _project(cx, edge, pair, coefficients):
    fields = cx.fields
    active, alpha, inverse = (tile.rows(edge, 1) for tile in coefficients)
    multiplier = fields['multiplier'].rows(edge, 1)
    points = [fields['position'].rows(node, 1) for node in pair]
    direction = cx.binary('sub', *points)
    length = _direction(cx, direction)
    zero = cx.binary('fill', length, 0.)
    solve = cx.binary('greater', length, zero)
    cx.release(zero)
    cx.issue('mul', solve, solve, active)
    cx.issue('sub', length, length, fields['rest_length'].rows(edge, 1))
    residual = cx.binary('mul', alpha, multiplier)
    cx.issue('add', residual, residual, length)
    cx.release(length)
    cx.issue('mul', residual, residual, inverse)
    cx.issue('neg', residual, residual)
    change = cx.select(solve, residual, 0.)
    cx.release(residual)
    cx.issue('add', multiplier, multiplier, change)
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), change)
    cx.release(change)
    for node, point, operation in zip(pair, points, ('add', 'sub'), strict=True):
        mass = fields['inv_mass'].rows(node, 1)
        for axis in range(3):
            moved = cx.binary('mul', direction.cols(axis), mass)
            cx.issue(operation, moved, point.cols(axis), moved)
            cx.issue('copy_if', point.cols(axis), moved, solve)
            cx.release(moved)
    cx.release(direction)
    cx.release(solve)


def emit(cx, model, constants):
    pairs, iterations, substeps = model
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    prediction, multiplier = fields['predicted_position'], fields['multiplier']
    step = cx.binary('scale', fields['timestep'], 1. / substeps)
    coefficients = _coefficients(cx, pairs, step) if iterations and len(pairs) else ()
    interval = cx.binary('fill', position, 1.)
    for axis in range(3):
        cx.issue('mul_rows', interval.cols(axis), interval.cols(axis), step)
    cx.release(step)
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    movable = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], movable, 0.)
    cx.release(movable)
    kick = cx.binary('mul', fields['acceleration'], interval)
    for _ in range(substeps):
        original = cx.binary('copy', position)
        cx.issue('add', velocity, velocity, kick)
        cx.issue('mul', velocity, velocity, interval)
        cx.issue('add', velocity, position, velocity)
        cx.issue('fill', prediction, prediction, 0.)
        for axis in range(3):
            cx.issue('copy_if', prediction.cols(axis), position.cols(axis), fields['valid'])
            cx.issue('copy_if', prediction.cols(axis), velocity.cols(axis), dynamic)
        cx.issue('copy', position, prediction)
        cx.issue('fill', multiplier, multiplier, 0.)
        for _ in range(iterations):
            for edge, pair in enumerate(pairs):
                _project(cx, edge, pair.tolist(), coefficients)
        cx.issue('sub', original, position, original)
        recovered = emit_div(cx, original, interval, seed=_vector_recip, steps=0)
        cx.release(original)
        cx.issue('fill', velocity, velocity, 0.)
        for axis in range(3):
            cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
        cx.release(recovered)
    for tile in (*coefficients, interval, dynamic, kick):
        cx.release(tile)


def build(endpoints, nparticle, iterations, substeps, G=1):
    pairs = np.asarray(endpoints)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer endpoint pairs')
    if (pairs < 0).any() or (pairs >= nparticle).any():
        raise ValueError('particle index out of range')
    for count, minimum in ((iterations, 0), (substeps, 1)):
        if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < minimum:
            raise ValueError('expected nonnegative integer iterations and positive integer substeps')
    cx = conv.Context(G)
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = nparticle
        if name == 'timestep':
            rows = 1
        elif name in ('rest_length', 'compliance', 'constraint_valid', 'multiplier'):
            rows = max(1, len(pairs))
        width = 3 if name in ('position', 'velocity', 'acceleration', 'predicted_position') else 1
        dtype = nl.int32 if name in ('valid', 'constraint_valid') else nl.float32
        cx.fields[name] = cx.temp(rows, width, dtype)
    emit(cx, (pairs, int(iterations), int(substeps)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def step_kernel(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, valid,
                    constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
                                       valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       step_kernel, shapes[:inputs], (np.float32,) * 7 + (np.int32,) * 2)


def pbd_compliant_step(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance, endpoints,
                       valid, constraint_valid, iterations, substeps) -> CompliantStep:
    """Simulate physical batches and return the last substep, without changing inputs."""
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape):
        raise ValueError('expected matching particle arrays')
    arrays = (position, velocity, acceleration, inv_mass, rest_length, compliance)
    if any(array.dtype != np.float32 for array in arrays):
        raise TypeError('kernel simulation requires float32 arrays')
    if valid.dtype != np.bool_ or constraint_valid.dtype != np.bool_ or not (inv_mass[valid] >= 0).all():
        raise ValueError('expected boolean masks and nonnegative valid inverse masses')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    nenv, particles = valid.shape
    kernel = build(endpoints, particles, iterations, substeps)
    edges = len(endpoints)
    if any(array.shape != (nenv, edges) for array in (rest_length, compliance, constraint_valid)):
        raise ValueError('expected matching constraint arrays')
    active = constraint_valid & valid[:, endpoints].all(axis=-1)
    for array in (rest_length[active], compliance[active]):
        if not (np.isfinite(array) & (array >= 0)).all():
            raise ValueError('expected finite nonnegative active constraint parameters')
    if not nenv or not particles:
        return CompliantStep(position.copy(), position.copy(), velocity.copy(), compliance.copy())
    if not edges:
        rest_length = compliance = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv,)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, rest_length=rest_length,
                           compliance=compliance, valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    predicted, projected, recovered, multiplier = (np.concatenate(parts)[:nenv, 0]
                                                   for parts in zip(*batches, strict=True))
    return CompliantStep(predicted, projected, recovered, multiplier[:, :edges, 0])
