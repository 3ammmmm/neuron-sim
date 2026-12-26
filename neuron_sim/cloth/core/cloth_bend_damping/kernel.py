"""Viscous cloth hinges on resident float32 node tiles and static connectivity."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothBendDamping(NamedTuple):
    angle_rate: np.ndarray
    moment: np.ndarray
    force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    dissipation: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_bend_damping', ('position', 'velocity', 'damping', 'active', 'fixed'),
                  ClothBendDamping._fields)


def _masked(cx, mask, vector):
    result = cx.binary('fill', vector, 0.)
    for axis in range(3):
        cx.issue('copy_if', result.cols(axis), vector.cols(axis), mask)
    return result


def _corners(cx, nodes, hinges, mask):
    corners = []
    for indices in zip(*hinges, strict=True):
        values = gather_static(cx, nodes, indices)
        corners.append(_masked(cx, mask, values))
        cx.release(values)
    return corners


def _inverse(cx, length, valid):
    return emit_recip_or(cx, length, valid, 0., seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)


def _gradients(cx, points, active):
    start, end, left, right = points
    edge = cx.binary('sub', end, start)
    length = _norm(cx, edge)
    valid = cx.binary('copy', active)
    faces = []
    for tip, origin in ((left, start), (right, end)):
        side = cx.binary('sub', tip, origin)
        normal = emit_cross(cx, edge, side) if origin is start else emit_cross(cx, side, edge)
        area = _norm(cx, normal)
        span = _norm(cx, side)
        cutoff = cx.binary('scale', length, float(np.finfo(np.float32).eps))
        cx.issue('mul', cutoff, cutoff, span)
        good = cx.binary('greater', area, cutoff)
        cx.issue('mul', valid, valid, good)
        _release(cx, side, span, cutoff, good)
        faces.append((tip, normal, area))

    inverse = _inverse(cx, length, valid)
    axis = _scale(cx, inverse, edge)
    grad_end = cx.binary('fill', edge, 0.)
    cx.release(edge)
    tips = []
    for tip, normal, area in faces:
        reciprocal = _inverse(cx, area, valid)
        unit = _scale(cx, reciprocal, normal)
        cx.issue('mul', reciprocal, reciprocal, length)
        gradient = _scale(cx, reciprocal, unit)
        cx.issue('neg', gradient, gradient)
        tips.append(gradient)
        arm = cx.binary('sub', tip, start)
        fraction = emit_dot3(cx, arm, axis)
        cx.issue('mul', fraction, fraction, inverse)
        contribution = _scale(cx, fraction, gradient)
        cx.issue('sub', grad_end, grad_end, contribution)
        _release(cx, normal, area, reciprocal, unit, arm, fraction, contribution)
    _release(cx, length, inverse, axis, *points)
    grad_start = cx.binary('add', *tips)
    cx.issue('add', grad_start, grad_start, grad_end)
    cx.issue('neg', grad_start, grad_start)
    return (grad_start, grad_end, *tips), valid


def emit(cx, hinges, position, velocity, damping, active, fixed):
    """Borrow node and hinge fields, returning seven owned tiles in binding order."""
    gradients, valid = _gradients(cx, _corners(cx, position, hinges, active), active)
    speeds = _corners(cx, velocity, hinges, valid)
    total = cx.binary('fill', damping, 0.)
    for gradient, speed in zip(gradients[1:], speeds[1:], strict=True):
        cx.issue('sub', speed, speed, speeds[0])
        term = emit_dot3(cx, gradient, speed)
        cx.issue('add', total, total, term)
        cx.release(term)
    rate = cx.select(valid, total, 0.)
    _release(cx, total, *speeds)
    zero = cx.binary('fill', rate, 0.)
    response = cx.binary('greater', damping, zero)
    magnitude = cx.binary('abs', rate)
    moving = cx.binary('greater', magnitude, zero)
    cx.issue('mul', response, response, moving)
    coefficient = cx.select(response, damping, 0.)
    product = cx.binary('mul', coefficient, rate)
    work = cx.binary('mul', product, rate)
    power = cx.select(response, work, 0.)
    cx.issue('neg', product, product)
    moment = cx.select(response, product, 0.)
    _release(cx, zero, magnitude, moving, coefficient, product, work)

    force = cx.temp(len(hinges), 12)
    for corner, gradient in enumerate(gradients):
        applied = _scale(cx, moment, gradient)
        masked = _masked(cx, response, applied)
        cx.issue('copy', force.cols(3 * corner, 3), masked)
        _release(cx, gradient, applied, masked)
    cx.release(response)
    nodes = cx.binary('fill', position, 0.)
    for row, indices in enumerate(hinges):
        for corner, node in enumerate(indices):
            scatter_add_static(cx, nodes, (node,), force.rows(row, 1).cols(3 * corner, 3))
    opposite = cx.binary('fill', nodes, 0.)
    cx.issue('sub', opposite, opposite, nodes)
    reaction = _masked(cx, fixed, opposite)
    cx.release(opposite)
    return rate, moment, force, nodes, reaction, power, valid


def build(m=None, G=1, *, hinges, vertices):
    hinges = np.asarray(hinges)
    if hinges.ndim != 2 or hinges.shape[1] != 4 or hinges.dtype.kind not in 'iu':
        raise ValueError('expected integer hinges (hinge, 4)')
    if (hinges < 0).any() or (hinges >= vertices).any():
        raise IndexError('hinge vertex out of bounds')
    topology = tuple(map(tuple, hinges.tolist()))
    if not topology:
        raise ValueError('physical kernel needs at least one hinge')
    if m is not None:
        return m.cache((__name__, G, topology, vertices), lambda: build(G=G, hinges=topology, vertices=vertices))
    cx = Context(G)
    count = len(topology)
    inputs = (cx.temp(vertices, 3), cx.temp(vertices, 3), cx.temp(count, 1), cx.temp(count, 1), cx.temp(vertices, 1))
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, velocity, damping, active, fixed):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((position, velocity, damping, active, fixed)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_bend_damping(position, velocity, hinges, damping=1.0, active=True, fixed=False, *, G=1):
    """Simulate ordered ABC/BAD hinges; fixed nodes retain their prescribed velocities."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node states (env, vertex, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 states')
    nenv, vertices = position.shape[:2]
    shape = (nenv, len(hinges))
    active = np.broadcast_to(active, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean activity and fixed masks')
    damping = np.broadcast_to(np.asarray(damping, np.float32), shape)
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, damping=damping, active=active, fixed=fixed)
    sizes = (shape, shape, (*shape, 4, 3), position.shape, position.shape, shape, shape)
    result = ClothBendDamping(*(np.zeros(size, np.float32) for size in sizes[:-1]), np.zeros(shape, bool))
    if not len(hinges) and hinges.shape == (0, 4) and hinges.dtype.kind in 'iu':
        return result
    program = build(G=G, hinges=hinges, vertices=vertices)
    batch = 128 * G
    for index, args in enumerate(program.batches(data)):
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[index * batch:(index + 1) * batch]
            chunk[:] = output.reshape(batch, *target.shape[1:])[:len(chunk)]
    coefficients = damping[result.valid]
    if not np.isfinite(coefficients).all() or (coefficients < 0).any():
        raise ValueError('damping must be finite and nonnegative')
    return result
