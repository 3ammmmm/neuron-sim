"""Frame-local connectivity and simultaneous point-joint response."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.constraint.maximal.maxcoord_loop_wake.static import BINDING
from neuron_sim.constraint.maximal.maximal_free_motion import kernel as maximal_free_motion
from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.sleep.island_sleep_update import kernel as island_sleep_update
from neuron_sim.solver.sleep.sleep_island_remap import kernel as remap


def execute_ops(slots, ops):
    for instruction in ops:
        op = instruction[0]
        if op in ('broadcast_mul', 'block_sub', 'rhs_sum', 'nonpositive'):
            _chol.execute_ops(slots, (instruction,))
        elif op in ('zero', 'min_body', 'members', 'outer', 'xor', 'diagonal', 'match', 'spread', 'scale_xyz'):
            island_sleep_update.execute_ops(slots, (instruction,))
        else:
            remap.execute_ops(slots, (instruction,))


def _transpose(cx, tile, dtype=nl.float32):
    return remap._issue(cx, 'transpose', cx.temp(*tile.shape[::-1], dtype), tile)


def _integer(cx, tile):
    result = cx.temp(*tile.shape, nl.int32)
    cx.issue('copy', result, tile)
    return result


def _masked(cx, mask, tile):
    result = cx.binary('fill', tile, 0.)
    return remap._issue(cx, 'overwrite', result, tile, mask)


def _connect(cx, pairs, dynamic, speed, asleep):
    """Merge live dynamic edges, but seed both endpoints even on disconnection."""
    fields = cx.fields
    source = cx.binary('fill', dynamic, 0.)
    for name in ('force', 'torque'):
        load = fields[name]
        zeros = island_sleep_update._issue(cx, 'zero', cx.temp(*load.shape), load)
        unloaded = cx.temp(*dynamic.shape)
        cx.issue('min_cols', unloaded, zeros)
        cx.issue('lt', unloaded, unloaded, 1.)
        cx.issue('add', source, source, unloaded)
        _math._release(cx, zeros, unloaded)

    edges = cx.temp(max(1, len(pairs)), 2)
    cx.issue('fill', edges, edges, 0.)
    live = cx.temp(edges.shape[0], 1)
    cx.issue('fill', live, live, 0.)
    arms = []
    if pairs:
        valid = fields['valid']
        points, ends = [], []
        for side in range(2):
            indices = tuple(pair[side] for pair in pairs)
            for slot, body in enumerate(indices):
                target = edges.rows(slot, 1).cols(side)
                cx.issue('fill', target, target, float(body))
            ends.append(_conv.gather_static(cx, dynamic, indices))
            quat = _conv.gather_static(cx, fields['xquat'], indices)
            anchor = _masked(cx, valid, fields['local_anchor'].cols(3 * side, 3))
            arm = _math.emit_rotate(cx, anchor, quat)
            arms.append(arm)
            twist = _conv.gather_static(cx, speed, indices)
            point = _math.emit_cross(cx, twist.cols(3, 3), arm)
            cx.issue('add', point, twist.cols(0, 3), point)
            points.append(point)
            _math._release(cx, quat, anchor, twist)
        cx.issue('mul', live, *ends)
        present = cx.binary('copy', valid)
        cx.issue('mul', live, live, present)
        relative = cx.binary('sub', points[1], points[0])
        norm = _math.emit_dot3(cx, relative, relative)
        limit = cx.binary('mul', fields['linear_threshold'])
        change = remap._issue(cx, 'gt', cx.temp(*live.shape), norm, limit)
        support = remap._issue(cx, 'ne', cx.temp(*live.shape), *ends)
        cx.issue('mul', change, change, support)
        switched = remap._issue(cx, 'ne', cx.temp(*live.shape), valid, fields['previous_valid'])
        cx.issue('mul', change, change, present)
        cx.issue('add', change, change, switched)
        for side in range(2):
            _conv.scatter_add_static(cx, source, tuple(pair[side] for pair in pairs), change)
        _math._release(cx, *points, *ends, relative, norm, limit, change, support, switched, present)
    cx.issue('ge', source, source, 1.)
    cx.issue('mul', source, source, dynamic)
    timers, sleepers, links, seeds = (_transpose(cx, tile) for tile in (fields['quiet_time'], asleep, live, source))
    mapped = remap.emit(cx, timers, sleepers, edges, links, seeds)
    labels = _transpose(cx, mapped[1], nl.int32)
    wake = _transpose(cx, mapped[-1], nl.int32)
    _math._release(cx, *mapped, timers, sleepers, links, seeds, source, live, edges)
    locked = cx.binary('lt', dynamic, 1.)
    missing = cx.temp(*labels.shape, nl.int32)
    cx.issue('fill', missing, missing, -1)
    cx.issue('copy_if', labels, missing, locked)
    _math._release(cx, locked, missing)
    return labels, wake, arms


def _free(cx, speed, active):
    fields = cx.fields
    rotation = _math.emit_quat_to_mat(cx, fields['xquat'])
    rotated = _math.emit_mat_mat(cx, rotation, fields['inertia'])
    transpose = _math.emit_mat_t(cx, rotation)
    world = _math.emit_mat_mat(cx, rotated, transpose)
    _math._release(cx, rotation, rotated, transpose)
    inverse = cx.temp(*world.shape)
    maximal_free_motion._inverse(cx, world, active, inverse)
    inv_mass = emit_recip_or(cx, fields['mass'], active, 0.)
    omega = speed.cols(3, 3)
    momentum = _math.emit_mat_vec(cx, world, omega)
    gyro = _math.emit_cross(cx, omega, momentum)
    net = cx.binary('sub', fields['torque'], gyro)
    alpha = _math.emit_mat_vec(cx, inverse, net)
    acceleration = _math._scale(cx, inv_mass, fields['force'])
    delta = _math._join(cx, acceleration, alpha)
    remap._issue(cx, 'product', delta, delta, fields['dt'])
    cx.issue('add', delta, speed, delta)
    remap._issue(cx, 'overwrite', speed, delta, active)
    _math._release(cx, world, momentum, gyro, net, alpha, acceleration, delta)
    return inv_mass, inverse


def _jacobians(cx, pairs, arms, enabled, inv_mass, inverse):
    """Place signed [I, -skew(arm)] and its inverse-mass weighted rows."""
    shape = (3 * len(pairs), 6 * inv_mass.shape[0])
    jac, weighted = cx.temp(*shape), cx.temp(*shape)
    for tile in (jac, weighted):
        cx.issue('fill', tile, tile, 0.)
    for side, arm in enumerate(arms):
        indices = tuple(pair[side] for pair in pairs)
        sign = cx.binary('scale', enabled, -1. if side == 0 else 1.)
        linear = _conv.gather_static(cx, inv_mass, indices)
        cx.issue('mul', linear, linear, sign)
        inertia = _conv.gather_static(cx, inverse, indices)
        signed = _math._scale(cx, sign, arm)
        angular = cx.temp(*arm.shape)
        for axis in range(3):
            head, tail = (axis + 1) % 3, (axis + 2) % 3
            cx.issue('fill', angular.cols(axis), angular.cols(axis), 0.)
            cx.issue('copy', angular.cols(head), signed.cols(tail))
            cx.issue('neg', angular.cols(tail), signed.cols(head))
            response = _math.emit_mat_t_vec(cx, inertia, angular)
            for slot, body in enumerate(indices):
                for tile, shift, spin in ((jac, sign, angular), (weighted, linear, response)):
                    block = tile.rows(3 * slot + axis, 1).cols(6 * body, 6)
                    cx.issue('copy', block.cols(axis), shift.rows(slot, 1))
                    cx.issue('copy', block.cols(3, 3), spin.rows(slot, 1))
            cx.release(response)
        _math._release(cx, sign, linear, inertia, signed, angular)
    return jac, weighted


def _response(cx, pairs, arms, active, speed, inv_mass, inverse):
    """Solve (J M^-1 J^T + R) impulse = -J speed, then commit both endpoints."""
    ends = [_conv.gather_static(cx, active, tuple(pair[side] for pair in pairs)) for side in range(2)]
    enabled = cx.binary('add', *ends)
    cx.issue('ge', enabled, enabled, 1.)
    valid = cx.binary('copy', cx.fields['valid'])
    cx.issue('mul', enabled, enabled, valid)
    _math._release(cx, *ends, valid)
    jac, weighted = _jacobians(cx, pairs, arms, enabled, inv_mass, inverse)
    size, width = jac.shape
    matrix, rhs = cx.temp(size, size), cx.temp(size, 1)
    work = cx.temp(size, width)
    flat = cx.temp(1, width)
    for body in range(speed.shape[0]):
        cx.issue('copy', flat.cols(6 * body, 6), speed.rows(body, 1))
    cx.issue('mul_rows', work, jac, flat)
    cx.issue('sum_cols', rhs, work)
    cx.issue('neg', rhs, rhs)
    for column in range(size):
        cx.issue('mul_rows', work, jac, weighted.rows(column, 1))
        cx.issue('sum_cols', matrix.cols(column), work)
        diagonal = matrix.rows(column, 1).cols(column)
        shift = cx.select(enabled.rows(column // 3, 1), cx.fields['regularization'], 1.)
        cx.issue('add', diagonal, diagonal, shift)
        cx.release(shift)
    _math._release(cx, work, jac, flat)
    pivots, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, pivots, rhs)
    _math._release(cx, matrix, pivots, failed)
    response = _transpose(cx, weighted)
    impulses = _transpose(cx, rhs)
    cx.issue('mul_rows', response, response, impulses)
    delta = cx.temp(width, 1)
    cx.issue('sum_cols', delta, response)
    row = _transpose(cx, delta)
    for body in range(speed.shape[0]):
        dest = speed.rows(body, 1)
        cx.issue('add', dest, dest, row.cols(6 * body, 6))
    impulse = cx.temp(len(pairs), 3)
    for slot in range(len(pairs)):
        cx.issue('copy', impulse.rows(slot, 1), impulses.cols(3 * slot, 3))
    joint_active = _integer(cx, enabled)
    _math._release(cx, weighted, response, rhs, impulses, delta, row, enabled)
    return joint_active, impulse


def emit(cx, pairs):
    """Borrow frame fields, returning resident outputs in physical binding order."""
    fields = cx.fields
    mass = fields['mass']
    zero = cx.binary('fill', mass, 0.)
    dynamic = cx.binary('greater', mass, zero)
    for name in ('fixed', 'kinematic'):
        cx.issue('copy_if', dynamic, zero, fields[name])
    asleep = cx.binary('copy', fields['sleeping'])
    dormant = cx.binary('mul', dynamic, asleep)
    cx.issue('lt', dormant, dormant, 1.)
    speed = _masked(cx, dormant, fields['qvel'])
    cx.release(dormant)
    labels, wake, arms = _connect(cx, pairs, dynamic, speed, asleep)
    flags = cx.temp(1, 1, nl.int32)
    cx.issue('fill', flags, flags, 0)
    cx.fields = dict(fields, body_island=labels, dynamic=dynamic, velocity=speed.cols(0, 3),
                     omega=speed.cols(3, 3), asleep=asleep, wake=wake, flags=flags, edges=None,
                     valid=None)
    timer, sleeping, faults = island_sleep_update.emit(cx, mass.shape[0], 0)
    cx.fields = fields
    cx.release(flags)
    active = cx.binary('lt', sleeping, 1)
    cx.issue('mul', active, active, dynamic)
    first = cx.binary('mul', active, asleep)
    inv_mass, inverse = _free(cx, speed, active)
    joints = ()
    if pairs:
        joints = _response(cx, pairs, arms, active, speed, inv_mass, inverse)
    _math._release(cx, inv_mass, inverse, *arms)
    retain = cx.binary('lt', dynamic, 1.)
    cx.issue('copy_if', retain, asleep, sleeping)
    velocity = _masked(cx, active, speed)
    remap._issue(cx, 'overwrite', velocity, fields['qvel'], retain)
    continuing = cx.binary('lt', wake, 1)
    cx.issue('mul', continuing, continuing, active)
    cx.issue('copy_if', continuing, zero, asleep)
    clean = cx.binary('lt', faults, 1)
    cx.issue('mul_rows', continuing, continuing, clean)
    cx.issue('add', continuing, continuing, retain)
    seed = _masked(cx, continuing, fields['qacc_warmstart'])
    cx.issue('copy_if', sleeping, fields['sleeping'], retain)
    cx.issue('copy_if', timer, fields['quiet_time'], retain)
    history = (fields['valid'],) if pairs else ()
    outputs = (labels, wake, _integer(cx, first), _integer(cx, active), *joints, velocity, seed,
               sleeping, timer, *history, faults)
    _math._release(cx, zero, dynamic, asleep, speed, active, first, retain, continuing, clean)
    return outputs


def build(m=None, G=1, *, nbody=None, body_id=None):
    """Specialize only the body count and endpoint table; broadcast inputs before batching."""
    if nbody is None:
        nbody = m.nbody
    indices = np.asarray(m.body_id if body_id is None else body_id)
    if nbody < 1 or indices.ndim != 2 or indices.shape[1] != 2 or indices.dtype.kind not in 'iu':
        raise ValueError('expected at least one body and an integer endpoint table')
    pairs = tuple(map(tuple, indices.tolist()))
    if any(left == right or not (0 <= left < nbody and 0 <= right < nbody) for left, right in pairs):
        raise ValueError('expected distinct in-range endpoints')
    if hasattr(m, 'cache'):
        return m.cache((__name__, G, nbody, pairs), lambda: build(G=G, nbody=nbody, body_id=indices))
    cx = _conv.Context(G)
    edges = len(pairs)
    rows = (nbody,) * 10 + (edges,) * 3 + (1,) * 5 + (nbody,) * 2
    widths = (3, 4, 6, 6, 1, 1, 1, 9, 3, 3, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    names = tuple(name for name in BINDING.reads if name != 'body_id')
    for name, count, width in zip(names, rows, widths, strict=True):
        if count:
            mask = name in ('sleeping', 'fixed', 'kinematic', 'valid', 'previous_valid')
            cx.fields[name] = cx.temp(count, width, nl.int32 if mask else nl.float32)
    inputs = tuple(cx.fields)
    ports = tuple(tile.slot for tile in emit(cx, pairs))
    edge_outputs = ('joint_active', 'impulse', 'previous_valid')
    outputs = tuple(name for name in BINDING.writes if edges or name not in edge_outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(ports)

    def launch(args):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, data in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=data)
        execute_ops(slots, ops)
        results = []
        for port in ports:
            result = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[port])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, mass, inertia, force, torque,
               local_anchor, valid, previous_valid, dt, regularization, linear_threshold, angular_threshold,
               sleep_duration, fixed, kinematic):
        return launch((xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, mass, inertia, force, torque,
                       local_anchor, valid, previous_valid, dt, regularization, linear_threshold, angular_threshold,
                       sleep_duration, fixed, kinematic))

    @nki.jit
    def free_kernel(xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, mass, inertia, force, torque,
                    dt, regularization, linear_threshold, angular_threshold, sleep_duration, fixed, kinematic):
        return launch((xpos, xquat, qvel, qacc_warmstart, sleeping, quiet_time, mass, inertia, force, torque,
                       dt, regularization, linear_threshold, angular_threshold, sleep_duration, fixed, kinematic))

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if edges else free_kernel, shapes[:len(inputs)], dtypes, inputs, outputs)
