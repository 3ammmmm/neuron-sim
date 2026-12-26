"""Ordered nonlinear projection of COM-relative point constraints."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('maximal_position_projection',
                  ('xpos', 'xquat', 'velocity', 'omega', 'inv_mass', 'inv_inertia', 'local_anchor', 'valid'),
                  ('xpos', 'xquat', 'velocity', 'omega', 'residual'))


class PositionProjectionResult(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    residual: np.ndarray


def _sandwich(cx, frame, matrix):
    left = _math.emit_mat_mat(cx, frame, matrix)
    transpose = _math.emit_mat_t(cx, frame)
    result = _math.emit_mat_mat(cx, left, transpose)
    _math._release(cx, left, transpose)
    return result


def _sum_pair(cx, values):
    return cx.binary('add', values.rows(0, 1), values.rows(1, 1))


def _response(cx, arm, world, mass):
    skew = cx.temp(2, 9)
    cx.issue('fill', skew, skew, 0.)
    for axis in range(3):
        head, tail = (axis + 1) % 3, (axis + 2) % 3
        cx.issue('neg', skew.cols(3 * head + tail), arm.cols(axis))
        cx.issue('copy', skew.cols(3 * tail + head), arm.cols(axis))
    angular = _sandwich(cx, skew, world)
    cx.release(skew)
    translation = _sum_pair(cx, mass)
    matrix = cx.temp(3, 3)
    for row in range(3):
        part = angular.cols(3 * row, 3)
        target = matrix.rows(row, 1)
        cx.issue('add', target, part.rows(0, 1), part.rows(1, 1))
        cx.issue('add', target.cols(row), target.cols(row), translation)
    cx.release(angular)
    magnitude = cx.binary('abs', world)
    cx.issue('neg', magnitude, magnitude)
    largest = cx.temp(2, 1)
    cx.issue('min_cols', largest, magnitude)
    cx.issue('neg', largest, largest)
    squared = _math.emit_dot3(cx, arm, arm)
    cx.issue('mul', squared, squared, largest)
    scale = _sum_pair(cx, squared)
    cx.issue('add', scale, scale, translation)
    _math._release(cx, translation, magnitude, largest, squared)
    return matrix, scale


def _guard(cx, matrix, inactive):
    for row in range(3):
        for col in range(3):
            entry = matrix.rows(row, 1).cols(col)
            value = cx.binary('fill', entry, float(row == col))
            cx.issue('copy_if', entry, value, inactive)
            cx.release(value)


def _impulse(cx, matrix, scale, anchors, valid):
    zero = cx.binary('fill', scale, 0.)
    positive = cx.binary('greater', scale, zero)
    inverse_scale = emit_recip_or(cx, scale, positive, 1.)
    shifted = cx.temp(3, 3)
    for col in range(3):
        cx.issue('mul_rows', shifted.cols(col), matrix.cols(col), inverse_scale)
        diagonal = shifted.rows(col, 1).cols(col)
        cx.issue('offset', diagonal, diagonal, -3. * float(np.finfo(np.float32).eps))
    unused, inactive = _chol.emit_factor(cx, shifted)
    _math._release(cx, positive, inverse_scale, shifted, unused)
    disabled = cx.binary('lt', valid, .5)
    cx.issue('copy_if', inactive, disabled, disabled)
    _guard(cx, matrix, inactive)
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.issue('copy_if', inactive, failed, failed)
    _guard(cx, matrix, failed)
    rhs = cx.temp(3, 1)
    pair = cx.temp(2, 3)
    for col in range(3):
        column = anchors.cols(col)
        value = rhs.rows(col, 1)
        cx.issue('sub', value, column.rows(0, 1), column.rows(1, 1))
        cx.issue('copy_if', value, zero, inactive)
        cx.issue('copy_if', inverse.rows(col, 1), failed, failed)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    for col in range(3):
        cx.issue('copy', pair.rows(1, 1).cols(col), rhs.rows(col, 1))
    cx.issue('neg', pair.rows(0, 1), pair.rows(1, 1))
    _math._release(cx, zero, inactive, disabled, inverse, failed, rhs)
    return pair


def _project(cx, ends, link):
    fields = cx.fields
    position, quat, mass, inertia = (_conv.gather_static(cx, fields[name], ends)
                                     for name in ('xpos', 'xquat', 'inv_mass', 'inv_inertia'))
    rotation = _math.emit_quat_to_mat(cx, quat)
    world = _sandwich(cx, rotation, inertia)
    _math._release(cx, rotation, inertia)
    arm = _math.emit_rotate(cx, fields['local_anchor'].rows(2 * link, 2), quat)
    anchors = cx.binary('add', position, arm)
    matrix, scale = _response(cx, arm, world, mass)
    pair = _impulse(cx, matrix, scale, anchors, fields['valid'].rows(link, 1))
    _math._release(cx, matrix, scale, anchors)
    moved = _math.emit_scale_add(cx, position, mass, pair)
    _conv.scatter_static(cx, fields['xpos'], ends, moved)
    torque = _math.emit_cross(cx, arm, pair)
    spin = _math.emit_mat_vec(cx, world, torque)
    _math._release(cx, moved, position, mass, world, arm, pair, torque)
    axis, angle = emit_normalize3(cx, spin)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, delta, quat)
    updated = _math._normalize_quat(cx, product)
    zero = cx.binary('fill', angle, 0.)
    active = cx.binary('greater', angle, zero)
    for col in range(4):
        cx.issue('copy_if', quat.cols(col), updated.cols(col), active)
    _conv.scatter_static(cx, fields['xquat'], ends, quat)
    _math._release(cx, spin, axis, angle, delta, product, updated, zero, active, quat)


def emit(cx, links, iterations=1):
    for _ in range(iterations):
        for link, ends in enumerate(links):
            _project(cx, ends, link)
    indices = tuple(body for ends in links for body in ends)
    position = _conv.gather_static(cx, cx.fields['xpos'], indices)
    quat = _conv.gather_static(cx, cx.fields['xquat'], indices)
    anchors = _math.emit_rotate(cx, cx.fields['local_anchor'], quat)
    cx.issue('add', anchors, position, anchors)
    for link in range(len(links)):
        cx.issue('sub', cx.fields['residual'].rows(link, 1), anchors.rows(2 * link + 1, 1), anchors.rows(2 * link, 1))
    _math._release(cx, position, quat, anchors)


def build(m=None, G=1, *, nbody=None, body_id=None, iterations=1):
    """Specialize to the static graph, not the environment-dependent geometry."""
    graph = np.asarray(m.body_id if body_id is None and m is not None else body_id)
    if graph.ndim != 2 or graph.shape[1] != 2 or not np.issubdtype(graph.dtype, np.integer):
        raise ValueError('expected two integer body indices per link')
    links = tuple(tuple(map(int, ends)) for ends in graph)
    if m is not None:
        return m.cache((__name__, G, links, iterations),
                       lambda: build(G=G, nbody=m.nbody, body_id=graph, iterations=iterations))
    if not links or any(min(ends) < 0 or max(ends) >= nbody or ends[0] == ends[1] for ends in links):
        raise ValueError('expected nonempty links with distinct in-range bodies')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    cx = _conv.Context(G)
    sizes = ((nbody, 3), (nbody, 4), (nbody, 3), (nbody, 3), (nbody, 1), (nbody, 9),
             (2 * len(links), 3), (len(links), 1), (len(links), 3))
    for name, size in zip((*BINDING.reads, 'residual'), sizes, strict=True):
        cx.fields[name] = cx.temp(*size)
    emit(cx, links, iterations)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            field = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            result.append(field)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:8], (np.float32,) * 7 + (np.int32,))


def run(xpos, xquat, velocity, omega, inv_mass, inv_inertia, body_id, local_anchor, iterations, valid=True,
        *, G=1, launch=None):
    """Pack the input arrays and replay one compiled sweep per iteration."""
    count, bodies, width = xpos.shape
    links = len(body_id)
    if width != 3 or xquat.shape != (count, bodies, 4) or velocity.shape != xpos.shape or omega.shape != xpos.shape:
        raise ValueError('expected three-vector body fields and wxyz quaternions')
    if any(field.dtype != np.float32 for field in (xpos, xquat, velocity, omega, inv_mass, inv_inertia, local_anchor)):
        raise ValueError('expected float32 body arrays')
    valid = np.broadcast_to(valid, (count, links))
    if valid.dtype != np.bool_ or (inv_mass < 0).any():
        raise ValueError('expected boolean valid and nonnegative inverse masses')
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError('expected nonnegative integer iterations')
    data = SimpleNamespace(nenv=count, xpos=xpos, xquat=xquat, velocity=velocity, omega=omega,
                           inv_mass=np.broadcast_to(inv_mass, (count, bodies)), valid=valid,
                           inv_inertia=np.broadcast_to(inv_inertia, (count, bodies, 3, 3)),
                           local_anchor=np.broadcast_to(local_anchor, (count, links, 2, 3)))
    if not links or not count:
        return PositionProjectionResult(xpos.copy(), xquat.copy(), velocity.copy(), omega.copy(),
                                        np.empty((count, links, 3), np.float32))
    leaf = build(G=G, nbody=bodies, body_id=body_id, iterations=min(iterations, 1))
    chunks = []
    for args in leaf.batches(data):
        for _ in range(max(1, iterations)):
            result = leaf.simulate_batch(*args) if launch is None else launch(leaf, *args)
            args = (*result[:4], *args[4:])
        chunks.append(result)
    return PositionProjectionResult(*(np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:count]
                                      for parts in zip(*chunks, strict=True)))
