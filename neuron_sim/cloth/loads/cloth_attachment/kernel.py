"""Resident float32 cloth attachments with shared, static face topology."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _scale, emit_cross
from neuron_sim.types import Binding

BINDING = Binding('cloth_attachment',
                  ('position', 'velocity', 'weights', 'anchor_position', 'anchor_velocity',
                   'stiffness', 'damping', 'offset', 'angular_velocity', 'active'),
                  ('point_position', 'point_velocity', 'point_force', 'node_force', 'anchor_force', 'anchor_torque'))
ClothAttachment = namedtuple('ClothAttachment', BINDING.writes)


def _zero(cx, rows):
    result = cx.temp(rows, 3)
    cx.issue('fill', result, result, 0.)
    return result


def emit(cx, bindings, position, velocity, weights, anchor_position, anchor_velocity,
         stiffness, damping, offset, angular_velocity, active):
    """Borrow resident inputs; return six owned tiles in binding order."""
    rows = len(bindings)
    *corners, anchors = zip(*bindings, strict=True)

    def masked(source, indices=None):
        values = gather_static(cx, source, indices) if indices is not None else source
        result = _zero(cx, rows)
        for axis in range(3):
            cx.issue('copy_if', result.cols(axis), values.cols(axis), active)
        if indices is not None:
            cx.release(values)
        return result

    bary = masked(weights)

    def interpolate(source):
        result = _zero(cx, rows)
        for corner, indices in enumerate(corners):
            values = masked(source, indices)
            term = _scale(cx, bary.cols(corner), values)
            cx.issue('add', result, result, term)
            cx.release(values)
            cx.release(term)
        return result

    point = interpolate(position)
    speed = interpolate(velocity)
    arm = masked(offset)
    omega = masked(angular_velocity, anchors)
    spin = emit_cross(cx, omega, arm)
    cx.release(omega)

    def load(source, shift, material, coefficient):
        delta = masked(source, anchors)
        cx.issue('add', delta, delta, shift)
        cx.issue('sub', delta, delta, material)
        factor = cx.select(active, coefficient, 0.)
        result = _scale(cx, factor, delta)
        cx.release(factor)
        cx.release(delta)
        return result

    force = load(anchor_position, arm, point, stiffness)
    drag = load(anchor_velocity, spin, speed, damping)
    cx.issue('add', force, force, drag)
    cx.release(drag)
    cx.release(spin)

    nodes = _zero(cx, position.shape[0])
    shares = [_scale(cx, bary.cols(corner), force) for corner in range(3)]
    for row, binding in enumerate(bindings):
        for vertex, share in zip(binding[:3], shares, strict=True):
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(row, 1))
    for share in shares:
        cx.release(share)
    cx.release(bary)

    reaction = cx.binary('neg', force)
    moment = emit_cross(cx, arm, reaction)
    cx.release(arm)
    anchor_force = _zero(cx, anchor_position.shape[0])
    torque = _zero(cx, anchor_position.shape[0])
    scatter_add_static(cx, anchor_force, anchors, reaction)
    scatter_add_static(cx, torque, anchors, moment)
    cx.release(reaction)
    cx.release(moment)
    return ClothAttachment(point, speed, force, nodes, anchor_force, torque)


def build(m=None, G=1, *, bindings, nnode, nanchor):
    """Specialize a nonempty batch to validated indices, never to runtime data."""
    topology = tuple(tuple(map(int, row)) for row in bindings)
    if m is not None:
        return m.cache((__name__, G, topology, nnode, nanchor),
                       lambda: build(G=G, bindings=topology, nnode=nnode, nanchor=nanchor))
    rows = len(topology)
    cx = Context(G)
    sizes = ((nnode, 3), (nnode, 3), (rows, 3), (nanchor, 3), (nanchor, 3),
             (rows, 1), (rows, 1), (rows, 3), (nanchor, 3))
    inputs = [cx.temp(*size) for size in sizes] + [cx.temp(rows, 1, nl.int32)]
    indices = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, velocity, weights, anchor_position, anchor_velocity,
               stiffness, damping, offset, angular_velocity, active):
        args = (position, velocity, weights, anchor_position, anchor_velocity,
                stiffness, damping, offset, angular_velocity, active)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        outputs = []
        for index in indices:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)], (np.float32,) * len(sizes) + (np.int32,))


def cloth_attachment(position, velocity, bindings, weights, anchor_position, anchor_velocity,
                     stiffness, damping, active=True, *, offset=0., angular_velocity=0., G=1):
    """Simulate the reference interface, with float32 state and world-space lever arms."""
    nenv = len(position)
    for points, speeds in ((position, velocity), (anchor_position, anchor_velocity)):
        if points.ndim != 3 or points.shape[-1] != 3 or speeds.shape != points.shape or len(points) != nenv:
            raise ValueError('expected matching (env, count, 3) states')
        if points.dtype != np.float32 or speeds.dtype != np.float32:
            raise TypeError('expected float32 states')
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 4 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (binding, 4) indices')
    shape = (nenv, len(bindings))
    active = np.broadcast_to(active, shape)
    if active.dtype != np.bool_:
        raise TypeError('expected boolean active mask')
    nnode, nanchor = position.shape[1], anchor_position.shape[1]
    topology = []
    for index, row in enumerate(bindings.tolist()):
        if not (all(0 <= node < nnode for node in row[:3]) and 0 <= row[3] < nanchor):
            if active[:, index].any():
                raise IndexError('active binding index out of range')
            row = [0] * 4
        if len(set(row[:3])) != 3 and active[:, index].any():
            raise ValueError('expected three distinct face vertices')
        topology.append(row)

    def broadcast(value, target):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    def coefficient(value):
        field = broadcast(value, shape)
        enabled = field[active]
        if not (np.isfinite(enabled) & (enabled >= 0)).all():
            raise ValueError('expected finite nonnegative active coefficients')
        return field

    weights = broadcast(weights, (*shape, 3))
    bary = weights[active]
    if not ((bary >= 0) & (bary <= 1)).all() or (abs(bary.sum(axis=1) - 1) > 3 * np.finfo(np.float32).eps).any():
        raise ValueError('expected barycentric weights in [0, 1] summing to one')
    data = SimpleNamespace(nenv=nenv, position=position, velocity=velocity, weights=weights, active=active,
                           anchor_position=anchor_position, anchor_velocity=anchor_velocity,
                           stiffness=coefficient(stiffness), damping=coefficient(damping),
                           offset=broadcast(offset, (*shape, 3)),
                           angular_velocity=broadcast(angular_velocity, anchor_position.shape))
    counts = (len(bindings),) * 3 + (nnode, nanchor, nanchor)
    result = ClothAttachment(*(np.zeros((nenv, count, 3), np.float32) for count in counts))
    if nenv and len(bindings) and nnode and nanchor:
        program = build(G=G, bindings=topology, nnode=nnode, nanchor=nanchor)
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for target, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = target[start:start + 128 * G]
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
