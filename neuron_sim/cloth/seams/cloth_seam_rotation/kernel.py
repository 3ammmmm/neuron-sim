"""Resident rotational springs between independently sampled panel frames."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import _join, _release, _scale, emit_cross, emit_dot3
from neuron_sim.cloth.thermal.cloth_thermal_bend.kernel import _inverse, _principal, _target
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothSeamRotation(NamedTuple):
    tangent: np.ndarray
    normal: np.ndarray
    angle: np.ndarray
    angular_velocity: np.ndarray
    energy: np.ndarray
    dissipation: np.ndarray
    moment: np.ndarray
    point_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_seam_rotation', ('position', 'velocity', 'coordinate', 'target_angle', 'stiffness',
                                         'damping', 'previous_angle', 'fixed', 'active'), ClothSeamRotation._fields)


def _sample(cx, state, indices, weights, enabled):
    point = cx.temp(len(indices), 3)
    cx.issue('fill', point, point, 0.)
    for nodes, weight in zip(indices.T, weights, strict=True):
        values = gather_static(cx, state, nodes)
        for col in range(3):
            safe = cx.select(enabled, values.cols(col), 0.)
            cx.issue('mul', safe, safe, weight)
            cx.issue('add', point.cols(col), point.cols(col), safe)
            cx.release(safe)
        cx.release(values)
    return point


def _geometry(cx, start, end, tip, valid):
    edge = cx.binary('sub', end, start)
    arm = cx.binary('sub', tip, start)
    _release(cx, start, end, tip)
    area = emit_cross(cx, edge, arm)
    length, size, span = (_norm(cx, vector) for vector in (edge, area, arm))
    threshold = cx.binary('scale', length, 2.**-23)
    cx.issue('mul', threshold, threshold, span)
    good = cx.binary('greater', size, threshold)
    cx.issue('mul', valid, valid, good)
    _release(cx, span, threshold, good)
    return edge, arm, area, length, size


def _align(cx, along, up, valid):
    first, second = along
    left, right = up
    cosine = emit_dot3(cx, first, second)
    reverse = cx.binary('lt', cosine, 0.)
    sign = cx.binary('scale', reverse, -2.)
    cx.issue('offset', sign, sign, 1.)
    aligned = _scale(cx, sign, second)
    cx.issue('neg', sign, sign)
    facing = _scale(cx, sign, right)
    _release(cx, reverse, sign)
    tangent, normal = _join(cx, first, aligned), _join(cx, left, facing)
    denominator = cx.binary('abs', cosine)
    cx.issue('offset', denominator, denominator, 1.)
    inverse = _inverse(cx, denominator, valid)
    total = cx.binary('add', first, aligned)
    axis = _scale(cx, inverse, total)
    _release(cx, cosine, denominator, inverse, total)
    projection = emit_dot3(cx, left, aligned)
    transported = _scale(cx, projection, axis)
    cx.issue('sub', transported, left, transported)
    cross = emit_cross(cx, transported, facing)
    sine = emit_dot3(cx, aligned, cross)
    cosine = emit_dot3(cx, transported, facing)
    safe = cx.select(valid, cosine, 1.)
    angle = emit_atan2(cx, sine, safe)
    _principal(cx, angle)
    _release(cx, aligned, facing, projection, transported, cross, sine, cosine, safe)
    return tangent, normal, angle, axis


def _gradient(cx, couple, along, up, arm, length, inv_length, inv_size):
    across = emit_cross(cx, up, along)
    load = emit_dot3(cx, couple, along)
    cx.issue('mul', load, load, length)
    cx.issue('mul', load, load, inv_size)
    tip = _scale(cx, load, up)
    tilt = emit_dot3(cx, couple, across)
    lever = emit_dot3(cx, arm, along)
    cx.issue('mul', lever, lever, load)
    cx.issue('add', tilt, tilt, lever)
    spin = emit_dot3(cx, couple, up)
    in_plane = _scale(cx, spin, across)
    out = _scale(cx, tilt, up)
    cx.issue('sub', in_plane, in_plane, out)
    end = _scale(cx, inv_length, in_plane)
    start = cx.binary('add', end, tip)
    cx.issue('neg', start, start)
    _release(cx, across, load, tilt, lever, spin, in_plane, out)
    return start, end, tip


def _response(cx, angle, rate, valid):
    fields = cx.fields
    good = cx.binary('copy', valid)
    for name in ('target_angle', 'previous_angle', 'stiffness', 'damping'):
        magnitude = cx.binary('abs', fields[name])
        finite = cx.binary('lt', magnitude, float('inf'))
        cx.issue('mul', good, good, finite)
        _release(cx, magnitude, finite)
        if name in ('stiffness', 'damping'):
            positive = cx.binary('ge', fields[name], 0.)
            cx.issue('mul', good, good, positive)
            cx.release(positive)
    bad = cx.binary('greater', valid, good)
    references = _join(cx, fields['target_angle'], fields['previous_angle'])
    cx.issue('neg', references, references)
    pair, enabled = _join(cx, angle, angle), _join(cx, good, good)
    delta = _target(cx, pair, references, enabled)
    _release(cx, pair, references, enabled)
    error = delta.cols(0)
    previous = cx.select(good, fields['previous_angle'], 0.)
    cx.issue('add', angle, previous, delta.cols(1))
    spring = cx.select(good, fields['stiffness'], 0.)
    viscosity = cx.select(good, fields['damping'], 0.)
    cx.issue('sub', valid, good, bad)
    _release(cx, good, bad)
    elastic = cx.binary('mul', spring, error)
    viscous = cx.binary('mul', viscosity, rate)
    torque = cx.binary('add', elastic, viscous)
    cx.issue('neg', torque, torque)
    energy = cx.binary('mul', error, error)
    cx.issue('scale', spring, spring, .5)
    cx.issue('mul', energy, spring, energy)
    loss = cx.binary('mul', rate, rate)
    cx.issue('mul', loss, loss, viscosity)
    _release(cx, previous, delta, spring, viscosity, elastic, viscous)
    return torque, energy, loss


def _assemble(cx, indices, weights, forces):
    nodes = cx.binary('fill', cx.fields['position'], 0.)
    weighted = [_scale(cx, weight, force) for pair, force in zip(weights, forces, strict=True) for weight in pair]
    for row, seam in enumerate(indices):
        for node, contribution in zip(seam.flat, weighted, strict=True):
            dest = nodes.rows(int(node), 1)
            cx.issue('add', dest, dest, contribution.rows(row, 1))
    _release(cx, *weighted)
    opposite = cx.binary('neg', nodes)
    reaction = cx.binary('fill', nodes, 0.)
    for col in range(3):
        cx.issue('copy_if', reaction.cols(col), opposite.cols(col), cx.fields['fixed'])
    cx.release(opposite)
    return nodes, reaction


def emit(cx, edges):
    """Borrow resident inputs and return complete output slots in binding order."""
    fields = cx.fields
    indices = edges.reshape(len(edges), 6, 2)
    coordinate = fields['coordinate']
    complement = cx.binary('neg', coordinate)
    cx.issue('offset', complement, complement, 1.)
    weights = [(complement.cols(index), coordinate.cols(index)) for index in range(6)]
    valid = cx.binary('copy', fields['active'])
    points = [_sample(cx, fields['position'], indices[:, index], pair, valid) for index, pair in enumerate(weights)]
    frames = [_geometry(cx, *points[offset:offset + 3], valid) for offset in (0, 3)]
    along, up, factors = [], [], []
    for edge, arm, area, length, size in frames:
        inv_length, inv_size = _inverse(cx, length, valid), _inverse(cx, size, valid)
        along.append(_scale(cx, inv_length, edge))
        up.append(_scale(cx, inv_size, area))
        factors.append((arm, length, inv_length, inv_size))
        _release(cx, edge, area, size)
    tangent, normal, angle, axis = _align(cx, along, up, valid)
    couples = cx.binary('neg', axis), axis
    gradients = []
    for side in range(2):
        gradients.extend(_gradient(cx, couples[side], along[side], up[side], *factors[side]))
        _release(cx, along[side], up[side], *factors[side])
    rate = cx.binary('fill', valid, 0.)
    for index, gradient in enumerate(gradients):
        velocity = _sample(cx, fields['velocity'], indices[:, index], weights[index], valid)
        term = emit_dot3(cx, gradient, velocity)
        cx.issue('add', rate, rate, term)
        _release(cx, velocity, term)
    torque, energy, loss = _response(cx, angle, rate, valid)
    directions = _join(cx, *couples)
    moment = _scale(cx, torque, directions)
    _release(cx, directions, *couples)
    forces = [_scale(cx, torque, gradient) for gradient in gradients]
    _release(cx, torque, *gradients)
    point_force = _join(cx, *forces)
    nodes, reaction = _assemble(cx, indices, weights, forces)
    _release(cx, complement, *forces)
    mask = cx.temp(len(edges), 1, nl.int32)
    cx.issue('copy', mask, valid)
    cx.release(valid)
    return tangent, normal, angle, rate, energy, loss, moment, point_force, nodes, reaction, mask


def build(nvertex, edges, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 4 or edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu' or not len(edges):
        raise ValueError('expected nonempty integer sample edges (seam, 2, 3, 2)')
    if any(not 0 <= int(node) < nvertex for node in edges.flat):
        raise IndexError('cloth node index out of bounds')
    cx = Context(G)
    sizes = [(nvertex, 3)] * 2 + [(len(edges), 6)] + [(len(edges), 1)] * 4 + [(nvertex, 1), (len(edges), 1)]
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('fixed', 'active') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, edges))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(position, velocity, coordinate, target_angle, stiffness, damping, previous_angle, fixed, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (position, velocity, coordinate, target_angle, stiffness, damping, previous_angle, fixed, active)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(sizes)], (np.float32,) * 7 + (np.int32,) * 2)


def cloth_seam_rotation(position, velocity, edges, coordinate, target_angle=0., stiffness=1., damping=0.,
                        fixed=False, active=True, previous_angle=None, *, G=1, launch=None):
    """Pack a float32 batch; default to NKI simulation for each physical launch."""
    if position.ndim != 3 or position.shape[-1] != 3 or velocity.shape != position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if position.dtype != np.float32 or velocity.dtype != np.float32:
        raise TypeError('expected float32 node states')
    edges = np.asarray(edges)
    if edges.ndim != 4 or edges.shape[1:] != (2, 3, 2) or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer sample edges (seam, 2, 3, 2)')
    coordinate = np.broadcast_to(np.asarray(coordinate, np.float32), edges.shape[:-1])
    if any(not 0 <= weight <= 1 for weight in coordinate.flat):
        raise ValueError('material coordinates must lie in [0, 1]')
    nenv, nvertex = position.shape[:2]
    shape = nenv, len(edges)
    fixed, active = np.broadcast_to(fixed, position.shape[:2]), np.broadcast_to(active, shape)
    if fixed.dtype != np.bool_ or active.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    history = 0. if previous_angle is None else previous_angle
    parameters = [np.broadcast_to(np.asarray(value, np.float32), shape)
                  for value in (target_angle, stiffness, damping, history)]
    inputs = (position, velocity, np.broadcast_to(coordinate, (nenv, *coordinate.shape)), *parameters, fixed, active)
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    sides = (*shape, 2, 3)
    sizes = [sides, sides, *[shape] * 4, sides, (*shape, 2, 3, 3), position.shape, position.shape]
    results = [np.zeros(size, np.float32) for size in sizes] + [np.zeros(shape, bool)]
    if len(edges):
        program = build(nvertex, edges, G)
        for batch, args in enumerate(program.batches(data)):
            values = program.simulate_batch(*args) if launch is None else launch(program, *args)
            if (values[-1] < 0).any():
                raise ValueError('expected finite parameters and nonnegative stiffness and damping')
            offset = batch * 128 * G
            for result, value in zip(results, values, strict=True):
                dest = result[offset:offset + 128 * G]
                dest[:] = value.reshape(128 * G, *dest.shape[1:])[:len(dest)]
    return ClothSeamRotation(*results)
