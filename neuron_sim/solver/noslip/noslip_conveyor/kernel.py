"""Moving-surface contact sweeps on standalone float32 batch ports."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection.kernel import emit as project
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class ConveyorResult(NamedTuple):
    impulse: np.ndarray
    cvel: np.ndarray
    target: np.ndarray
    slip: np.ndarray
    work: np.ndarray


BINDING = Binding('noslip_conveyor', ('cvel', 'inv_mass', 'inv_inertia', 'body_id', 'arm', 'frame',
                                      'surface_xmat', 'surface_vel', 'normal_impulse', 'friction', 'valid'),
                  ConveyorResult._fields)


def _dot(cx, left, right):
    products = cx.binary('mul_rows' if right.shape[0] == 1 else 'mul', left, right)
    result = cx.temp(left.shape[0], 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _transport(cx, frame, surface_xmat, surface_vel, valid):
    world = [_math.emit_mat_vec(cx, surface_xmat.cols(9 * side, 9), surface_vel.cols(3 * side, 3))
             for side in range(2)]
    relative = cx.binary('sub', *world)
    _math._release(cx, *world)
    target = cx.temp(valid.shape[0], 2)
    cx.issue('fill', target, target, 0.)
    for axis in range(2):
        speed = _math.emit_dot3(cx, frame.cols(3 + 3 * axis, 3), relative)
        cx.issue('copy_if', target.cols(axis), speed, valid)
        cx.release(speed)
    cx.release(relative)
    return target


def _rows(cx, mass, inertia, ids, arm, tangent, valid):
    count = valid.shape[0]
    jac = cx.temp(count, 6 * mass.shape[0])
    response = cx.temp(*jac.shape)
    cx.issue('fill', jac, jac, 0.)
    for side in range(2):
        linear = cx.binary('scale', tangent, float(2 * side - 1))
        angular = _math.emit_cross(cx, arm.cols(3 * side, 3), linear)
        for body in range(mass.shape[0]):
            distance = cx.binary('offset', ids.cols(side), -float(body))
            magnitude = cx.binary('abs', distance)
            match = cx.binary('le', magnitude, 0.)
            mask = cx.select(valid, match, 0.)
            for col in range(6):
                source = (angular if col < 3 else linear).cols(col % 3)
                cx.issue('copy_if', jac.cols(6 * body + col), source, mask)
            _math._release(cx, distance, magnitude, match, mask)
        _math._release(cx, linear, angular)
    for body in range(mass.shape[0]):
        matrix = cx.temp(count, 9)
        for slot in range(count):
            cx.issue('copy', matrix.rows(slot, 1), inertia.rows(body, 1))
        angular = _math.emit_mat_vec(cx, matrix, jac.cols(6 * body, 3))
        cx.issue('copy', response.cols(6 * body, 3), angular)
        _math._release(cx, matrix, angular)
        for col in range(6 * body + 3, 6 * body + 6):
            cx.issue('mul_rows', response.cols(col), jac.cols(col), mass.rows(body, 1))
    return jac, response


def _factor(cx, jac, response):
    diagonal = _dot(cx, jac[0], response[0])
    coupling = _dot(cx, jac[1], response[0])
    tail = _dot(cx, jac[1], response[1])
    product = cx.binary('mul', diagonal, tail)
    square = cx.binary('mul', coupling, coupling)
    zero = cx.binary('fill', diagonal, 0.)
    usable = cx.binary('greater', product, square)
    positive = cx.binary('greater', diagonal, zero)
    cx.issue('mul', usable, usable, positive)
    safe = cx.select(usable, diagonal, 1.)
    first = emit_rsqrt(cx, safe)
    cx.issue('mul', coupling, coupling, first)
    cx.issue('mul', square, coupling, coupling)
    cx.issue('sub', tail, tail, square)
    cx.issue('greater', positive, tail, zero)
    cx.issue('mul', usable, usable, positive)
    _math._release(cx, diagonal, product, square, zero, positive, safe)
    safe = cx.select(usable, tail, 1.)
    second = emit_rsqrt(cx, safe)
    _math._release(cx, safe, tail)
    return first, coupling, second, usable


def _visit(cx, slot, jac, response, factor, velocity, target, impulse, normal, friction):
    first, coupling, second, usable = (tile.rows(slot, 1) for tile in factor)
    previous = impulse.rows(slot, 1)
    trial = cx.temp(1, 2)
    for axis in range(2):
        speed = _dot(cx, jac[axis].rows(slot, 1), velocity)
        cx.issue('sub', trial.cols(axis), target.rows(slot, 1).cols(axis), speed)
        cx.release(speed)
    head, tail = trial.cols(0), trial.cols(1)
    cx.issue('mul', head, head, first)
    term = cx.binary('mul', head, coupling)
    cx.issue('sub', tail, tail, term)
    cx.issue('mul', tail, tail, second)
    cx.issue('mul', tail, tail, second)
    cx.issue('mul', term, tail, coupling)
    cx.issue('sub', head, head, term)
    cx.issue('mul', head, head, first)
    cx.release(term)
    cx.issue('add', trial, trial, previous)
    projected = project(cx, normal.rows(slot, 1), friction.rows(slot, 1), trial, usable)
    cx.issue('sub', trial, projected, previous)
    cx.issue('copy', previous, projected)
    cx.release(projected)
    changes = [_math._scale(cx, trial.cols(axis), response[axis].rows(slot, 1)) for axis in range(2)]
    cx.issue('add', changes[0], *changes)
    cx.issue('add', velocity, velocity, changes[0])
    _math._release(cx, trial, *changes)


def emit(cx, cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel,
         normal_impulse, friction, valid, iterations):
    target = _transport(cx, frame, surface_xmat, surface_vel, valid)
    rows = [_rows(cx, inv_mass, inv_inertia, body_id, arm, frame.cols(3 + 3 * axis, 3), valid)
            for axis in range(2)]
    jac, response = zip(*rows, strict=True)
    velocity = cx.temp(1, 6 * cvel.shape[0])
    for body in range(cvel.shape[0]):
        cx.issue('copy', velocity.cols(6 * body, 6), cvel.rows(body, 1))
    impulse = cx.binary('fill', target, 0.)
    if iterations:
        factor = _factor(cx, jac, response)
        for _ in range(iterations):
            for slot in range(valid.shape[0]):
                _visit(cx, slot, jac, response, factor, velocity, target, impulse, normal_impulse, friction)
        _math._release(cx, *factor)
    _math._release(cx, *response)
    slip = cx.temp(*target.shape)
    for axis in range(2):
        speed = _dot(cx, jac[axis], velocity)
        cx.issue('sub', slip.cols(axis), speed, target.cols(axis))
        _math._release(cx, speed, jac[axis])
    result = cx.temp(*cvel.shape)
    for body in range(cvel.shape[0]):
        dest = result.rows(body, 1)
        cx.issue('copy', dest, velocity.cols(6 * body, 6))
        delta = cx.binary('sub', dest, cvel.rows(body, 1))
        magnitude = cx.binary('abs', delta)
        unchanged = cx.binary('le', magnitude, 0.)
        cx.issue('copy_if', dest, cvel.rows(body, 1), unchanged)
        _math._release(cx, delta, magnitude, unchanged)
    cx.release(velocity)
    work = _dot(cx, impulse, target)
    zero = cx.binary('fill', work, 0.)
    cx.issue('add', work, zero, work)
    cx.release(zero)
    return impulse, result, target, slip, work


def build(m=None, G=1, *, nbody, ncon, iterations):
    if any(type(size) is not int for size in (nbody, ncon, iterations)) or min(nbody, ncon) < 1 or iterations < 0:
        raise ValueError('expected positive body and contact counts and nonnegative iterations')
    if m is not None:
        return m.cache((__name__, G, nbody, ncon, iterations),
                       lambda: build(G=G, nbody=nbody, ncon=ncon, iterations=iterations))
    cx = _conv.Context(G)
    widths = (6, 1, 9, 2, 6, 9, 18, 6, 1, 1, 1)
    inputs = [cx.temp(nbody if index < 3 else ncon, width, nl.int32 if index in (3, 10) else nl.float32)
              for index, width in enumerate(widths)]
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel,
               normal_impulse, friction, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat,
                                        surface_vel, normal_impulse, friction, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for position, index in enumerate(outputs):
            nisa.dma_copy(dst=result[position], src=slots[index])
        return tuple(result)

    types = tuple(np.int32 if index in (3, 10) else np.float32 for index in range(len(inputs)))
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], types)


def noslip_conveyor(cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel,
                    normal_impulse, friction, valid, iterations):
    nenv, ncon = valid.shape
    if iterations < 0:
        raise ValueError('iterations must be nonnegative')
    if not nenv or not ncon:
        pair = np.empty((nenv, ncon, 2), np.float32)
        return ConveyorResult(pair, cvel.copy(), pair.copy(), pair.copy(), np.empty(valid.shape, np.float32))
    inputs = (cvel, inv_mass, inv_inertia, body_id, arm, frame, surface_xmat, surface_vel, normal_impulse,
              friction, valid)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    program = build(nbody=cvel.shape[1], ncon=ncon, iterations=iterations)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    values = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:nenv] for parts in zip(*batches, strict=True)]
    return ConveyorResult(*values[:4], values[4][..., 0])
