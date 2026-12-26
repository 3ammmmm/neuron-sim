"""Ordered XPBD curvature projection with a runtime particle permutation."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ChainCurvatureStep(NamedTuple):
    predicted_position: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray


class Model(NamedTuple):
    particles: int
    nodes: int
    closed: bool
    iterations: int


BINDING = Binding('pbd_chain_curvature',
                  ('timestep', 'initial_position', 'initial_velocity', 'acceleration', 'inv_mass', 'target_curvature',
                   'reference_length', 'compliance', 'chain', 'valid', 'constraint_valid'),
                  (*ChainCurvatureStep._fields, 'dynamic', 'active'))


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _copy_if(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _gather(cx, model, mass):
    fields = cx.fields
    points = cx.temp(model.nodes, 3)
    weights = cx.temp(model.nodes, 1)
    present = cx.temp(model.nodes, 1, nl.int32)
    for tile in (points, weights, present):
        cx.issue('fill', tile, tile, 0)
    selectors = []
    for particle in range(model.particles):
        match = cx.binary('ge', fields['chain'], particle)
        upper = cx.binary('lt', fields['chain'], particle + 1)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        selectors.append(match)
        for node in range(model.nodes):
            for dst, src in ((points, fields['position']), (weights, mass), (present, fields['valid'])):
                _copy_if(cx, dst.rows(node, 1), src.rows(particle, 1), match.rows(node, 1))
    return points, weights, present, selectors


def _geometry(cx, points, axis, dual, enabled):
    """Compute both edge projectors together, retaining just one Jacobian row."""
    edges = cx.binary('sub', points.rows(1, 2), points.rows(0, 2))
    squared = emit_dot3(cx, edges, edges)
    zero = cx.binary('fill', squared, 0.)
    positive = cx.binary('greater', squared, zero)
    usable = cx.binary('mul', positive.rows(0, 1), positive.rows(1, 1))
    cx.issue('mul', usable, usable, enabled)
    safe = cx.select(positive, squared, 1.)
    inverse = emit_rsqrt(cx, safe, seed=lambda ctx, arg: ctx.binary('rsqrt_exact', arg), steps=0)
    tangent = _scale(cx, inverse, edges)
    component = tangent.cols(axis)
    transverse = [cx.binary('abs', edges.cols(col)) for col in range(3) if col != axis]
    cx.issue('add', transverse[0], *transverse)
    axial = cx.binary('le', transverse[0], 0.)
    cx.issue('mul', axial, axial, positive)
    direction = cx.binary('lt', edges.cols(axis), 0.)
    cx.issue('scale', direction, direction, -2.)
    cx.issue('offset', direction, direction, 1.)
    cx.issue('copy_if', component, direction, axial)
    _release(cx, *transverse, axial, direction, squared, zero, positive, safe, edges)
    curvature = cx.binary('sub', component.rows(1, 1), component.rows(0, 1))
    cx.issue('mul', curvature, curvature, dual)
    projector = _scale(cx, component, tangent)
    cx.issue('neg', projector, projector)
    cx.issue('offset', projector.cols(axis), projector.cols(axis), 1.)
    outer = _scale(cx, inverse, projector)
    _release(cx, tangent, projector, inverse)
    gradient = cx.temp(3, 3)
    for col in range(3):
        cx.issue('mul_rows', outer.cols(col), outer.cols(col), dual)
    left, middle, right = (gradient.rows(index, 1) for index in range(3))
    cx.issue('copy', left, outer.rows(0, 1))
    cx.issue('copy', right, outer.rows(1, 1))
    cx.issue('add', middle, left, right)
    cx.issue('neg', middle, middle)
    cx.release(outer)
    return curvature, gradient, usable


def _component(cx, points, weights, axis, dual, enabled, alpha, target, multiplier):
    curvature, gradient, usable = _geometry(cx, points, axis, dual, enabled)
    terms = emit_dot3(cx, gradient, gradient)
    cx.issue('mul', terms, terms, weights)
    response = cx.binary('add', terms.rows(0, 1), terms.rows(1, 1))
    cx.issue('add', response, response, terms.rows(2, 1))
    zero = cx.binary('fill', response, 0.)
    solve = cx.binary('greater', response, zero)
    cx.issue('mul', solve, solve, usable)
    _release(cx, terms, zero, usable)
    cx.issue('add', response, response, alpha)
    safe = cx.select(solve, response, 1.)
    inverse = _inverse(cx, safe)
    residual = cx.binary('sub', target, curvature)
    penalty = cx.binary('mul', alpha, multiplier)
    cx.issue('sub', residual, residual, penalty)
    cx.issue('mul', residual, residual, inverse)
    change = cx.select(solve, residual, 0.)
    cx.issue('add', multiplier, multiplier, change)
    _release(cx, safe, response, inverse, curvature, residual, penalty, solve)
    scale = cx.binary('mul_rows', weights, change)
    delta = _scale(cx, scale, gradient)
    cx.issue('add', delta, points, delta)
    magnitude = cx.binary('abs', scale)
    zero = cx.binary('fill', scale, 0.)
    moving = cx.binary('greater', magnitude, zero)
    _copy_if(cx, points, delta, moving)
    _release(cx, magnitude, zero, moving, scale, delta, gradient, change)


def _centers(model):
    return range(model.nodes) if model.closed else range(1, model.nodes - 1)


def _project(cx, model, mass, step):
    fields = cx.fields
    points, weights, present, selectors = _gather(cx, model, mass)
    active, multiplier = fields['active'], fields['multiplier']
    cx.issue('fill', active, active, 0)
    cx.issue('fill', multiplier, multiplier, 0.)
    square = cx.binary('mul', step, step)
    factor = _inverse(cx, square)
    cx.release(square)
    rows = []
    for center in _centers(model):
        nodes = ((center - 1) % model.nodes, center, (center + 1) % model.nodes)
        one = cx.temp(1, 1)
        cx.issue('fill', one, one, 1.)
        enabled = cx.select(fields['constraint_valid'].rows(center, 1), one, 0.)
        for node in nodes:
            mask = cx.select(present.rows(node, 1), one, 0.)
            cx.issue('mul', enabled, enabled, mask)
            cx.release(mask)
        cx.issue('copy', active.rows(center, 1), enabled)
        lengths = [cx.select(enabled, fields['reference_length'].rows(index, 1), 0.) for index in nodes[:2]]
        zero = cx.binary('fill', one, 0.)
        for length in lengths:
            positive = cx.binary('greater', length, zero)
            cx.issue('mul', enabled, enabled, positive)
            cx.release(positive)
        mean = cx.binary('add', *lengths)
        cx.issue('scale', mean, mean, .5)
        safe = cx.select(enabled, mean, 1.)
        dual = _inverse(cx, safe)
        alpha = cx.select(enabled, fields['compliance'].rows(center, 1), 0.)
        cx.issue('mul', alpha, alpha, factor)
        _release(cx, one, zero, *lengths, mean, safe)
        rows.append((center, nodes, enabled, dual, alpha))
    _release(cx, present, factor)
    for _ in range(model.iterations):
        for center, nodes, enabled, dual, alpha in rows:
            triple = conv.gather_static(cx, points, nodes)
            masses = conv.gather_static(cx, weights, nodes)
            for axis in range(3):
                target = fields['target_curvature'].rows(center, 1).cols(axis)
                _component(cx, triple, masses, axis, dual, enabled, alpha, target,
                           multiplier.rows(center, 1).cols(axis))
            conv.scatter_static(cx, points, nodes, triple)
            _release(cx, triple, masses)
    for _, _, enabled, dual, alpha in rows:
        _release(cx, enabled, dual, alpha)
    for particle, match in enumerate(selectors):
        for node in range(model.nodes):
            _copy_if(cx, fields['position'].rows(particle, 1), points.rows(node, 1), match.rows(node, 1))
        cx.release(match)
    _release(cx, points, weights)


def emit(cx, model, constants):
    fields = cx.fields
    step = fields['timestep']
    mass = cx.select(fields['valid'], fields['inv_mass'], 0.)
    zero = cx.binary('fill', mass, 0.)
    dynamic = fields['dynamic']
    cx.issue('greater', dynamic, mass, zero)
    cx.release(zero)
    predicted, position, velocity = (fields[name] for name in BINDING.writes[:3])
    cx.issue('fill', predicted, predicted, 0.)
    _copy_if(cx, predicted, fields['initial_position'], fields['valid'])
    cx.issue('mul_rows', velocity, fields['acceleration'], step)
    cx.issue('add', velocity, velocity, fields['initial_velocity'])
    cx.issue('mul_rows', velocity, velocity, step)
    cx.issue('add', velocity, velocity, predicted)
    _copy_if(cx, predicted, velocity, dynamic)
    cx.issue('copy', position, predicted)
    _project(cx, model, mass, step.cols(0))
    cx.release(mass)
    inverse = _inverse(cx, step)
    displacement = cx.binary('sub', position, fields['initial_position'])
    cx.issue('mul_rows', displacement, displacement, inverse)
    cx.issue('fill', velocity, velocity, 0.)
    _copy_if(cx, velocity, displacement, dynamic)
    _release(cx, displacement, inverse)


def build(m, G=1):
    cx = conv.Context(G)
    particles, nodes = m.particles, m.nodes
    inputs = ((1, 3), *((particles, 3),) * 3, (particles, 1), (nodes, 3), (nodes - 1 + m.closed, 1),
              (nodes, 1), (nodes, 1), (particles, 1), (nodes, 1))
    outputs = ((particles, 3),) * 3 + ((nodes, 3), (particles, 1), (nodes, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, inputs + outputs, strict=True):
        integer = name in ('chain', 'valid', 'constraint_valid', 'dynamic', 'active')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(timestep, position, velocity, acceleration, inv_mass, target, lengths, compliance, chain, valid,
               enabled):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((timestep, position, velocity, acceleration, inv_mass, target, lengths,
                                       compliance, chain, valid, enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = []
        for index in writes:
            output = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            result.append(output)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(inputs)], (np.float32,) * 8 + (np.int32,) * 3)


def prepare(timestep, position, velocity, acceleration, inv_mass, target_curvature, reference_length, compliance,
            chain, closed, valid, constraint_valid, iterations):
    dt = np.asarray(timestep, dtype=np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected a finite positive scalar timestep')
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    if not isinstance(closed, (bool, np.bool_)):
        raise TypeError('expected boolean closed flag')
    if (position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape
            or acceleration.shape != position.shape):
        raise ValueError('expected matching (E,P,3) particle vectors')
    envs, particles = position.shape[:2]
    chain = np.asarray(chain)
    if (chain.ndim != 1 or chain.dtype.kind not in 'iu' or chain.size < 2 + int(closed)
            or (chain < 0).any() or (chain >= particles).any() or np.unique(chain).size != chain.size):
        raise ValueError('expected distinct, in-range chain indices')
    model = Model(particles, chain.size, bool(closed), int(iterations))
    shape = (envs, model.nodes)
    if (inv_mass.shape != (envs, particles) or valid.shape != inv_mass.shape or compliance.shape != shape
            or target_curvature.shape != (*shape, 3) or constraint_valid.shape != shape
            or reference_length.shape != (envs, model.nodes - 1 + model.closed)):
        raise ValueError('inconsistent particle, node or edge shapes')
    floats = (position, velocity, acceleration, inv_mass, target_curvature, reference_length, compliance)
    if valid.dtype != bool or constraint_valid.dtype != bool or any(array.dtype != np.float32 for array in floats):
        raise TypeError('expected float32 inputs and boolean masks')
    if not np.isfinite(inv_mass[valid]).all() or (inv_mass[valid] < 0).any():
        raise ValueError('expected finite nonnegative inverse masses')
    for center in _centers(model):
        nodes = chain[[center - 1, center, (center + 1) % model.nodes]]
        check = constraint_valid[:, center] & valid[:, nodes].all(axis=1)
        if not np.isfinite(target_curvature[check, center]).all():
            raise ValueError('expected finite targets')
        for array in (reference_length[check][:, [center - 1, center]], compliance[check, center]):
            if not np.isfinite(array).all() or (array < 0).any():
                raise ValueError('expected finite nonnegative reference lengths and compliance')
    return model, SimpleNamespace(nenv=envs, timestep=np.broadcast_to(dt, (envs, 3)), initial_position=position,
                                  initial_velocity=velocity, acceleration=acceleration, inv_mass=inv_mass,
                                  target_curvature=target_curvature, reference_length=reference_length,
                                  compliance=compliance, chain=np.broadcast_to(chain, shape), valid=valid,
                                  constraint_valid=constraint_valid)


def pbd_chain_curvature(timestep, position, velocity, acceleration, inv_mass, target_curvature, reference_length,
                        compliance, chain, closed, valid, constraint_valid, iterations) -> ChainCurvatureStep:
    model, data = prepare(timestep, position, velocity, acceleration, inv_mass, target_curvature, reference_length,
                          compliance, chain, closed, valid, constraint_valid, iterations)
    if not data.nenv:
        return ChainCurvatureStep(*(np.empty_like(array) for array in (position, position, velocity, target_curvature)))
    kernel = build(model)
    batches = [kernel.simulate_batch(*args)[:4] for args in kernel.batches(data)]
    return ChainCurvatureStep(*(np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)))
