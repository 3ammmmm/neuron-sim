"""Sequential compliant attachment to moving triangular faces, batched over environments."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding


class SurfaceBind(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    anchor: np.ndarray
    multiplier: np.ndarray
    correction: np.ndarray
    no_response: np.ndarray


BINDING = Binding('pbd_surface_bind',
                  ('timestep', 'position', 'velocity', 'acceleration', 'inv_mass', 'weights', 'compliance',
                   'valid', 'constraint_valid'), SurfaceBind._fields)


def _vector_seed(cx, value):
    return cx.binary('recip_exact', value)


def _xyz(cx, scalar):
    vector = cx.temp(scalar.shape[0], 3)
    for axis in range(3):
        cx.issue('copy', vector.cols(axis), scalar)
    return vector


class _Coefficients(NamedTuple):
    active: conv.Tile
    solve: conv.Tile
    alpha: conv.Tile
    inverse: conv.Tile
    weights: tuple
    mobility: tuple
    moving: tuple


def _coefficients(cx, bindings):
    fields = cx.fields
    active = cx.binary('copy', fields['constraint_valid'])
    for indices in bindings.T:
        valid = conv.gather_static(cx, fields['valid'], indices)
        cx.issue('mul', active, active, valid)
        cx.release(valid)
    weights = []
    mobility = []
    moving = []
    zero = cx.binary('fill', active, 0.)
    response = cx.temp(*active.shape)
    for end, indices in enumerate(bindings.T):
        raw = conv.gather_static(cx, fields['inv_mass'], indices)
        mass = cx.select(active, raw, 0.)
        cx.release(raw)
        if end:
            weight = cx.select(active, fields['weights'].cols(end - 1), 0.)
            weights.append(_xyz(cx, weight))
            cx.issue('mul', mass, mass, weight)
            cx.issue('mul', weight, mass, weight)
            cx.issue('add', response, response, weight)
            cx.release(weight)
        else:
            cx.issue('copy', response, mass)
        positive = cx.binary('greater', mass, zero)
        moving.append(_xyz(cx, positive))
        cx.release(positive)
        if end:
            cx.issue('neg', mass, mass)
        mobility.append(_xyz(cx, mass))
        cx.release(mass)
    solve = cx.binary('greater', response, zero)
    cx.release(zero)
    cx.issue('le', fields['no_response'], solve, 0.)
    compliance = cx.select(solve, fields['compliance'], 0.)
    square = cx.binary('mul', fields['timestep'], fields['timestep'])
    divisor = cx.binary('fill', active, 1.)
    cx.issue('mul_rows', divisor, divisor, square)
    cx.release(square)
    alpha = emit_div(cx, compliance, divisor, seed=_vector_seed, steps=0)
    cx.release(compliance)
    cx.release(divisor)
    cx.issue('add', response, response, alpha)
    safe = cx.select(solve, response, 1.)
    cx.release(response)
    inverse = emit_recip(cx, safe, seed=_vector_seed, steps=0)
    cx.release(safe)
    vectors = tuple(_xyz(cx, tile) for tile in (active, solve, alpha, inverse))
    for tile in (active, solve, alpha, inverse):
        cx.release(tile)
    return _Coefficients(*vectors, tuple(weights), tuple(mobility), tuple(moving))


def _project(cx, row, nodes, coefficients):
    fields = cx.fields
    points = [fields['position'].rows(node, 1) for node in nodes]
    multiplier = fields['multiplier'].rows(row, 1)
    residual = cx.binary('copy', points[0])
    for point, weight in zip(points[1:], coefficients.weights, strict=True):
        term = cx.binary('mul', point, weight.rows(row, 1))
        cx.issue('sub', residual, residual, term)
        cx.release(term)
    scaled = cx.binary('mul', multiplier, coefficients.alpha.rows(row, 1))
    cx.issue('add', residual, residual, scaled)
    cx.release(scaled)
    cx.issue('mul', residual, residual, coefficients.inverse.rows(row, 1))
    cx.issue('neg', residual, residual)
    change = cx.select(coefficients.solve.rows(row, 1), residual, 0.)
    cx.release(residual)
    cx.issue('add', multiplier, multiplier, change)
    for end, point in enumerate(points):
        delta = cx.binary('mul', change, coefficients.mobility[end].rows(row, 1))
        total = fields['correction'].rows(4 * row + end, 1)
        cx.issue('add', total, total, delta)
        cx.issue('add', delta, point, delta)
        cx.issue('copy_if', point, delta, coefficients.moving[end].rows(row, 1))
        cx.release(delta)
    cx.release(change)


def emit(cx, model, constants):
    bindings, iterations = model
    fields = cx.fields
    position, velocity = fields['position'], fields['velocity']
    prediction = fields['predicted_position']
    original = cx.binary('copy', position)
    step = cx.binary('fill', position, 1.)
    for axis in range(3):
        cx.issue('mul_rows', step.cols(axis), step.cols(axis), fields['timestep'])
    zero = cx.binary('fill', fields['inv_mass'], 0.)
    positive = cx.binary('greater', fields['inv_mass'], zero)
    cx.release(zero)
    dynamic = cx.select(fields['valid'], positive, 0.)
    cx.release(positive)
    kick = cx.binary('mul', fields['acceleration'], step)
    cx.issue('add', velocity, velocity, kick)
    cx.release(kick)
    cx.issue('mul', velocity, velocity, step)
    cx.issue('add', velocity, position, velocity)
    for name in ('predicted_position', 'anchor', 'multiplier', 'correction'):
        cx.issue('fill', fields[name], fields[name], 0.)
    for axis in range(3):
        cx.issue('copy_if', prediction.cols(axis), original.cols(axis), fields['valid'])
        cx.issue('copy_if', prediction.cols(axis), velocity.cols(axis), dynamic)
    cx.issue('copy', position, prediction)
    if len(bindings):
        coefficients = _coefficients(cx, bindings)
        for _ in range(iterations):
            for row, nodes in enumerate(bindings.tolist()):
                _project(cx, row, nodes, coefficients)
        for end, indices in enumerate(bindings.T[1:]):
            vertices = conv.gather_static(cx, position, indices)
            cx.issue('mul', vertices, vertices, coefficients.weights[end])
            cx.issue('add', fields['anchor'], fields['anchor'], vertices)
            cx.release(vertices)
        anchor = cx.select(coefficients.active, fields['anchor'], 0.)
        cx.issue('copy', fields['anchor'], anchor)
        cx.release(anchor)
        for tile in (*coefficients[:4], *coefficients.weights, *coefficients.mobility, *coefficients.moving):
            cx.release(tile)
    else:
        cx.issue('fill', fields['no_response'], fields['no_response'], 1.)
    cx.issue('sub', original, position, original)
    recovered = emit_div(cx, original, step, seed=_vector_seed, steps=0)
    cx.release(original)
    cx.release(step)
    cx.issue('fill', velocity, velocity, 0.)
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), dynamic)
    cx.release(recovered)
    cx.release(dynamic)


def build(bindings, nparticle, iterations, G=1):
    """Specialize only the topology, particle count, sweep count and batch width."""
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (C, 4) bindings')
    if (bindings < 0).any() or (bindings >= nparticle).any():
        raise ValueError('binding index out of range')
    if not isinstance(iterations, (int, np.integer)) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = conv.Context(G)
    count = max(1, len(bindings))
    for name in dict.fromkeys((*BINDING.reads, *BINDING.writes)):
        rows = nparticle
        if name == 'timestep':
            rows = 1
        elif name == 'correction':
            rows = count * 4
        elif name in ('weights', 'compliance', 'constraint_valid', 'anchor', 'multiplier', 'no_response'):
            rows = count
        integer = name in ('valid', 'constraint_valid', 'no_response')
        width = 1 if integer or name in ('timestep', 'inv_mass', 'compliance') else 3
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, (bindings, int(iterations)), ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def bind_kernel(timestep, position, velocity, acceleration, inv_mass, weights, compliance, valid, constraint_valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, weights, compliance,
                                       valid, constraint_valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2], result[3], result[4], result[5], result[6]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       bind_kernel, shapes[:inputs], (np.float32,) * 7 + (np.int32,) * 2)


def pbd_surface_bind(timestep, position, velocity, acceleration, inv_mass, weights, compliance, bindings,
                     valid, constraint_valid, iterations) -> SurfaceBind:
    """Validate array inputs and simulate a complete step in physical batches."""
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape or inv_mass.shape != position.shape[:2]
            or valid.shape != inv_mass.shape or valid.dtype != np.bool_):
        raise ValueError('expected matching particle arrays and boolean validity')
    if any(array.dtype != np.float32 for array in (position, velocity, acceleration, inv_mass, weights, compliance)):
        raise TypeError('kernel simulation requires float32 arrays')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative valid inverse masses')
    nenv, particles = valid.shape
    kernel = build(bindings, max(1, particles), iterations)
    count = len(bindings)
    shape = (nenv, count)
    if weights.shape != (*shape, 3) or compliance.shape != shape or constraint_valid.shape != shape:
        raise ValueError('expected matching constraint arrays')
    if constraint_valid.dtype != np.bool_:
        raise TypeError('expected boolean constraint validity')
    if not particles and count:
        raise ValueError('binding index out of range')
    active = constraint_valid & valid[:, bindings].all(axis=-1)
    if any(len(set(nodes)) != 4 for nodes in bindings[active.any(axis=0)]):
        raise ValueError('active bindings require four distinct particles')
    bary = weights[active]
    if (not np.isfinite(bary).all() or ((bary < 0) | (bary > 1)).any()
            or (abs(bary.sum(axis=-1) - 1) > 3 * np.finfo(np.float32).eps).any()):
        raise ValueError('invalid active barycentric weights')
    if not np.isfinite(compliance[active]).all() or (compliance[active] < 0).any():
        raise ValueError('expected finite nonnegative active compliance')
    if not nenv or not particles:
        return SurfaceBind(position.copy(), position.copy(), velocity.copy(), weights.copy(), weights.copy(),
                           np.empty((*shape, 4, 3), np.float32), constraint_valid.copy())
    if not count:
        weights = np.zeros((nenv, 1, 3), np.float32)
        compliance = np.zeros((nenv, 1), np.float32)
        constraint_valid = np.zeros((nenv, 1), bool)
    data = SimpleNamespace(nenv=nenv, timestep=np.broadcast_to(dt, (nenv,)), position=position, velocity=velocity,
                           acceleration=acceleration, inv_mass=inv_mass, weights=weights, compliance=compliance,
                           valid=valid, constraint_valid=constraint_valid)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    predicted, projected, recovered, anchors, multipliers, corrections, flags = (
        np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True))
    return SurfaceBind(predicted, projected, recovered, anchors[:, :count], multipliers[:, :count],
                       corrections[:, :4 * count].reshape(*shape, 4, 3), flags[:, :count, 0].astype(bool))
