"""Variable-duration TGS on standalone body, contact and frame-cache ports."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.friction_disk_projection import kernel as friction_disk_projection
from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_tangent_response import kernel as tgs_tangent_response
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class FrameHistory(NamedTuple):
    contact_id: np.ndarray
    body: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    frame: np.ndarray
    impulse: np.ndarray
    timestep: np.ndarray


class HistoryTrace(NamedTuple):
    source: np.ndarray
    seed: np.ndarray
    impulse: np.ndarray
    cumulative: np.ndarray
    covered: np.ndarray
    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray
    history: FrameHistory


BINDING = Binding('tgs_history_timestep', (
    'xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'force', 'contact_id', 'body',
    'anchor', 'frame', 'gap0', 'friction', 'valid', 'duration', 'anchor_tol',
    *('old_' + name for name in FrameHistory._fields),
), (*HistoryTrace._fields[:-1], *('next_' + name for name in FrameHistory._fields)))


def _constant(cx, value, rows=1, width=1, dtype=nl.float32):
    result = cx.temp(rows, width, dtype)
    cx.issue('fill', result, result, value)
    return result


def _replace(cx, dest, src, mask):
    for col in range(dest.shape[1]):
        cx.issue('copy_if', dest.cols(col), src.cols(col), mask)


def _masked(cx, mask, value):
    result = _constant(cx, 0., *value.shape)
    _replace(cx, result, value, mask)
    return result


def _same(cx, left, right):
    difference = cx.temp(1, 1, nl.int32)
    cx.ops.append(('xor', difference.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1
    return cx.select(difference, cx.zero, cx.one)


def _key(cx, fields, index):
    pair = fields.body.rows(index, 1)
    return fields.contact_id.rows(index, 1), pair.cols(0), pair.cols(1)


def _match(cx, current, other, enabled):
    for left, right in zip(current, other, strict=True):
        enabled = cx.binary('mul', enabled, _same(cx, left, right))
    return enabled


def _positive(cx, scalar):
    return cx.binary('greater', scalar, cx.zero)


def _restore(cx, data, old, index, previous, available, tolerance):
    op = cx.binary
    key = _key(cx, data, index)
    anchor = data.anchor.rows(index, 1)
    friction = data.friction.rows(index, 1)
    valid = data.valid.rows(index, 1)
    first = live = cx.zero
    for step in reversed(range(valid.shape[1])):
        moving = _positive(cx, data.duration.cols(step))
        present = cx.select(valid.cols(step), cx.one, 0.)
        first = cx.select(moving, present, first)
        live = cx.select(moving, cx.select(present, cx.one, live), live)
    live = cx.select(op('signbit', key[0]), cx.zero, live)
    for earlier, contact in enumerate(previous):
        same = _match(cx, key, _key(cx, data, earlier), contact.live)
        delta = op('abs', op('sub', anchor, contact.anchor))
        for col in range(6):
            same = cx.select(delta.cols(col), cx.zero, same)
        live = cx.select(same, cx.zero, live)
    frame = _masked(cx, live, data.frame.rows(index, 1))
    anchor = _masked(cx, live, anchor)
    source = _constant(cx, -1, dtype=nl.int32)
    best = _constant(cx, float('inf'))
    eligible = op('mul', live, first)
    for slot, free in enumerate(available):
        match = _match(cx, key, _key(cx, old, slot), op('mul', eligible, free))
        delta = op('sub', old.anchor.rows(slot, 1), anchor)
        costs = []
        for offset in (0, 3):
            diff = delta.cols(offset, 3)
            cost = _math.emit_dot3(cx, diff, diff)
            match = cx.select(op('greater', cost, tolerance), cx.zero, match)
            costs.append(cost)
        cost = op('add', *costs)
        better = op('mul', match, op('greater', best, cost))
        cx.issue('copy_if', best, cost, better)
        cx.issue('copy_if', source, _constant(cx, slot, dtype=nl.int32), better)
    world = _constant(cx, 0., 1, 3)
    duration = _constant(cx, 0.)
    for slot, free in enumerate(available):
        chosen = _same(cx, source, _constant(cx, slot, dtype=nl.int32))
        available[slot] = cx.select(chosen, cx.zero, free)
        push = _math.emit_mat_t_vec(cx, old.frame.rows(slot, 1), old.impulse.rows(slot, 1))
        _replace(cx, world, push, chosen)
        cx.issue('copy_if', duration, old.timestep.rows(slot, 1), chosen)
    matched = _positive(cx, duration)
    rate = _math._scale(cx, emit_recip_or(cx, duration, matched, 0.), _math.emit_mat_vec(cx, frame, world))
    normal = cx.select(_positive(cx, rate.cols(0)), rate.cols(0), 0.)
    tangent = friction_disk_projection.emit(cx, normal, friction, rate.cols(1, 2), matched)
    masks = [[_same(cx, side, _constant(cx, body, dtype=nl.int32)) for body in range(data.xpos.shape[0])]
             for side in key[1:]]
    return SimpleNamespace(live=live, source=source, frame=frame, anchor=anchor, friction=friction, masks=masks,
                           rate=_math._join(cx, normal, tangent), ongoing=cx.zero, total=_constant(cx, 0., 1, 3),
                           covered=cx.zero, gap=data.gap0.rows(index, 1), valid=valid)


def _gather(cx, field, masks):
    result = _constant(cx, 0., 1, field.shape[1])
    for body, mask in enumerate(masks):
        _replace(cx, result, field.rows(body, 1), mask)
    return result


def _prepare(cx, contact, rotation, displacement, step, moving, dt, inverse):
    op = cx.binary
    arms, motions = [], []
    for side, masks in enumerate(contact.masks):
        matrix = _gather(cx, rotation, masks)
        arm = _math.emit_mat_vec(cx, matrix, contact.anchor.cols(3 * side, 3))
        arms.append(arm)
        if step:
            change = op('sub', arm, contact.initial[side])
            motions.append(op('add', _gather(cx, displacement, masks), change))
    contact.arms = arms
    gap = contact.gap
    normal = contact.frame.cols(0, 3)
    if step:
        gap = op('add', gap, _math.emit_dot3(cx, normal, op('sub', motions[1], motions[0])))
    else:
        contact.initial = arms
    valid = cx.select(contact.valid.cols(step), op('mul', moving, contact.live), 0.)
    lever = _math._join(cx, *arms)
    _, contact.mass = tgs_normal_mass.emit(cx, lever, _constant(cx, 0., 1, 6), contact.masses,
                                           contact.inertias, normal, valid)
    active = contact.active = _positive(cx, contact.mass)
    enabled = _constant(cx, 0, dtype=nl.int32)
    cx.issue('copy_if', enabled, _constant(cx, 1, dtype=nl.int32), active)
    response, _ = tgs_tangent_response.emit(cx, contact.masses, contact.inertias, lever,
                                             contact.frame.cols(3, 6), enabled)
    first, cross, second = (response.cols(col) for col in (0, 1, 3))
    det = op('sub', op('mul', first, second), op('mul', cross, cross))
    solve = op('mul', _positive(cx, first), _positive(cx, det))
    contact.solve = solve
    contact.response = first, cross, second, emit_recip_or(cx, det, solve, 0.)
    contact.target = op('mul', op('neg', gap), inverse)
    contact.rate = _masked(cx, cx.select(moving, active, cx.one), contact.rate)
    contact.seed = contact.impulse = _math._scale(cx, dt, contact.rate)


def _apply(cx, contact, velocities, push):
    for side, (linear, angular) in enumerate(velocities):
        signed = push if side else cx.binary('neg', push)
        torque = _math.emit_cross(cx, contact.arms[side], signed)
        spin = _math.emit_mat_vec(cx, contact.inertias.cols(9 * side, 9), torque)
        velocities[side] = (_math.emit_scale_add(cx, linear, contact.masses.cols(side), signed),
                            cx.binary('add', angular, spin))


def _relative(cx, contact, velocities):
    points = [cx.binary('add', linear, _math.emit_cross(cx, angular, contact.arms[side]))
              for side, (linear, angular) in enumerate(velocities)]
    return cx.binary('sub', points[1], points[0])


def _commit(cx, contact, linear, angular, warm):
    op = cx.binary
    velocities = [(_gather(cx, linear, masks), _gather(cx, angular, masks)) for masks in contact.masks]
    if warm:
        push = _math.emit_mat_t_vec(cx, contact.frame, contact.seed)
        _apply(cx, contact, velocities, push)
    else:
        axis = contact.frame.cols(0, 3)
        speed = _math.emit_dot3(cx, _relative(cx, contact, velocities), axis)
        normal, change = tgs_normal_impulse.emit(cx, speed, contact.target, contact.mass,
                                                 contact.impulse.cols(0), contact.active)
        _apply(cx, contact, velocities, _math._scale(cx, change, axis))
        relative = _relative(cx, contact, velocities)
        axes = [contact.frame.cols(offset, 3) for offset in (3, 6)]
        slip = [_math.emit_dot3(cx, axis, relative) for axis in axes]
        first, cross, second, inverse = contact.response
        old = contact.impulse.cols(1, 2)
        trial = cx.temp(1, 2)
        for col, diagonal in enumerate((second, first)):
            diff = op('sub', op('mul', cross, slip[1 - col]), op('mul', diagonal, slip[col]))
            cx.issue('add', trial.cols(col), old.cols(col), op('mul', diff, inverse))
        projected = friction_disk_projection.emit(cx, normal, contact.friction, trial, contact.solve)
        tangent = op('copy', old)
        _replace(cx, tangent, projected, contact.solve)
        delta = op('sub', tangent, old)
        push = op('add', *(_math._scale(cx, delta.cols(col), axis) for col, axis in enumerate(axes)))
        _apply(cx, contact, velocities, push)
        contact.impulse = _math._join(cx, normal, tangent)
    for masks, pair in zip(contact.masks, velocities, strict=True):
        for body, mask in enumerate(masks):
            write = op('mul', mask, contact.active)
            for field, value in zip((linear, angular), pair, strict=True):
                _replace(cx, field.rows(body, 1), value, write)


def _integrate(cx, quat, angular, dt):
    axis, speed = emit_normalize3(cx, angular)
    angle = cx.binary('mul', speed, dt)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    result = _math._normalize_quat(cx, _math.emit_quat_mul(cx, delta, quat))
    updated = cx.binary('copy', quat)
    _replace(cx, updated, result, cx.binary('greater', angle, _constant(cx, 0., angle.shape[0])))
    return updated


def emit(cx, data, iterations):
    """Emit a frame; only the static capacities and sweep count are specialized."""
    op = cx.binary
    cx.zero, cx.one = _constant(cx, 0.), _constant(cx, 1.)
    old = FrameHistory(*(getattr(data, 'old_' + name) for name in FrameHistory._fields))
    available = []
    for slot in range(old.valid.shape[0]):
        duration = old.timestep.rows(slot, 1)
        finite = op('lt', duration, float('inf'))
        available.append(cx.select(old.valid.rows(slot, 1), op('mul', finite, _positive(cx, duration)), 0.))
    tolerance = op('mul', data.anchor_tol, data.anchor_tol)
    slots, steps = data.valid.shape
    bodies = data.xpos.shape[0]
    contacts = []
    for index in range(slots):
        contact = _restore(cx, data, old, index, contacts, available, tolerance)
        contact.masses = _math._join(cx, *(_gather(cx, data.inv_mass, masks) for masks in contact.masks))
        contact.inertias = _math._join(cx, *(_gather(cx, data.inv_inertia, masks) for masks in contact.masks))
        contacts.append(contact)
    source = cx.temp(slots, 1, nl.int32)
    anchor, frame = cx.temp(slots, 6), cx.temp(slots, 9)
    for index, contact in enumerate(contacts):
        for field, value in ((source, contact.source), (anchor, contact.anchor), (frame, contact.frame)):
            cx.issue('copy', field.rows(index, 1), value)
    trace = [cx.temp(rows, steps * width) for rows, width in (
        (slots, 3), (slots, 3), (slots, 3), (slots, 1), (bodies, 3), (bodies, 4), (bodies, 3), (bodies, 3))]
    linear, angular, quat = op('copy', data.linear), op('copy', data.angular), data.xquat
    displacement = _constant(cx, 0., bodies, 3)
    for step in range(steps):
        dt = data.duration.cols(step)
        moving = _positive(cx, dt)
        inverse = emit_recip_or(cx, dt, moving, 0.)
        times = op('mul_rows', _constant(cx, 1., bodies), dt)
        linear = _math.emit_scale_add(cx, linear, op('mul', times, data.inv_mass), data.force)
        rotation = _math.emit_quat_to_mat(cx, quat)
        for contact in contacts:
            _prepare(cx, contact, rotation, displacement, step, moving, dt, inverse)
            _commit(cx, contact, linear, angular, True)
        for _ in range(iterations):
            for contact in contacts:
                _commit(cx, contact, linear, angular, False)
        for index, contact in enumerate(contacts):
            active = contact.active
            restart = cx.select(contact.ongoing, cx.zero, active)
            total = _masked(cx, cx.select(restart, cx.zero, cx.one), contact.total)
            contact.total = op('add', total, contact.impulse)
            contact.covered = op('add', cx.select(restart, cx.zero, contact.covered), cx.select(active, dt, 0.))
            contact.ongoing = cx.select(moving, active, contact.ongoing)
            values = contact.seed, contact.impulse, contact.total, contact.covered
            for dest, value in zip(trace[:4], values, strict=True):
                width = value.shape[1]
                cx.issue('copy', dest.rows(index, 1).cols(step * width, width), value)
        displacement = _math.emit_scale_add(cx, displacement, times, linear)
        quat = _integrate(cx, quat, angular, times)
        for dest, value in zip(trace[4:], (op('add', data.xpos, displacement), quat, linear, angular), strict=True):
            width = value.shape[1]
            cx.issue('copy', dest.cols(step * width, width), value)
    valid = _constant(cx, 0, slots, dtype=nl.int32)
    for index, contact in enumerate(contacts):
        cx.issue('copy_if', valid.rows(index, 1), _constant(cx, 1, dtype=nl.int32), contact.ongoing)
    return (source, *trace, data.contact_id, data.body, anchor, valid, frame,
            op('copy', trace[2].cols(3 * (steps - 1), 3)), op('copy', trace[3].cols(steps - 1)))


def build(m=None, G=1, *, nbody=2, nslot=1, steps=1, iterations=1, nold=None):
    nold = nslot if nold is None else nold
    sizes = nbody, nslot, steps, iterations, nold
    if any(not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 1 for size in sizes):
        raise ValueError('expected positive capacities and iteration count')
    if m is not None:
        return m.cache((__name__, G, *sizes), lambda: build(G=G, nbody=nbody, nslot=nslot, steps=steps,
                                                            iterations=iterations, nold=nold))
    cx = _conv.Context(G)
    layout = ([(nbody, width) for width in (3, 4, 3, 3, 1, 9, 3)]
              + [(nslot, width) for width in (1, 2, 6, 9, 1, 1, steps)] + [(1, steps), (1, 1)]
              + [(nold, width) for width in (1, 2, 6, 1, 9, 3, 1)])
    integers = ('contact_id', 'body', 'valid', 'old_contact_id', 'old_body', 'old_valid')
    inputs = {name: cx.temp(rows, width, nl.int32 if name in integers else nl.float32)
              for name, (rows, width) in zip(BINDING.reads, layout, strict=True)}
    outputs = tuple(tile.slot for tile in emit(cx, SimpleNamespace(**inputs), iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, force, contact_id, body, anchor, frame,
               gap0, friction, valid, duration, anchor_tol, old_contact_id, old_body, old_anchor, old_valid,
               old_frame, old_impulse, old_timestep):
        sources = (xpos, xquat, linear, angular, inv_mass, inv_inertia, force, contact_id, body, anchor, frame,
                   gap0, friction, valid, duration, anchor_tol, old_contact_id, old_body, old_anchor, old_valid,
                   old_frame, old_impulse, old_timestep)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, src in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=src)
        for instruction in ops:
            if instruction[0] == 'xor':
                nisa.tensor_tensor(dst=_conv._view(slots, instruction[1]), data1=_conv._view(slots, instruction[2]),
                                   data2=_conv._view(slots, instruction[3]), op=nl.bitwise_xor,
                                   engine=nisa.vector_engine)
            else:
                _conv.execute_ops(slots, (instruction,))
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    types = tuple(np.int32 if name in integers else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(inputs)], types)


def tgs_history_timestep(xpos, xquat, linear, angular, inv_mass, inv_inertia, force, contact_id, body,
                         anchor, frame, gap0, friction, valid, duration, iterations, history=None,
                         anchor_tol=0, *, G=1, launch=None):
    """Pack standalone float32 tensors; launch accepts a kernel and one physical input batch."""
    if xpos.dtype != np.float32 or duration.dtype != np.float32 or valid.dtype != np.bool_:
        raise TypeError('expected float32 state and boolean validity')
    rows, slots, steps = valid.shape
    bodies = xpos.shape[1]
    capacity = max(1, slots)
    if not slots:
        contact_id = np.full((rows, 1), -1, np.int32)
        body = np.zeros((rows, 1, 2), np.int32)
        anchor = np.zeros((rows, 1, 2, 3), np.float32)
        frame = np.zeros((rows, 1, 3, 3), np.float32)
        gap0 = friction = np.zeros((rows, 1), np.float32)
        valid = np.zeros((rows, 1, steps), bool)
    if history is None or not history.valid.shape[1]:
        history = FrameHistory(contact_id, body, anchor, np.zeros_like(contact_id, bool), frame,
                               np.zeros((rows, capacity, 3), np.float32), 0.)
    kernel = build(G=G, nbody=bodies, nslot=capacity, steps=steps, iterations=iterations, nold=history.valid.shape[1])
    data = SimpleNamespace(nenv=rows, xpos=xpos, xquat=xquat, linear=linear, angular=angular, inv_mass=inv_mass,
                           inv_inertia=inv_inertia, force=force, contact_id=contact_id, body=body, anchor=anchor,
                           frame=frame, gap0=gap0, friction=np.broadcast_to(friction, contact_id.shape), valid=valid,
                           duration=duration, anchor_tol=np.broadcast_to(anchor_tol, (rows,)))
    for name in FrameHistory._fields:
        setattr(data, 'old_' + name, getattr(history, name))
    data.old_timestep = np.broadcast_to(history.timestep, history.valid.shape)
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    shapes = [(capacity,), *((capacity, steps, 3),) * 3, (capacity, steps),
              *((bodies, steps, width) for width in (3, 4, 3, 3)), (capacity,), (capacity, 2), (capacity, 2, 3),
              (capacity,), (capacity, 3, 3), (capacity, 3), (capacity,)]
    result = []
    for index, (parts, shape) in enumerate(zip(zip(*batches, strict=True), shapes, strict=True)):
        value = np.concatenate(parts).reshape(-1, *shape)[:rows]
        result.append(value if 5 <= index < 9 else value[:, :slots])
    result[12] = result[12].astype(bool)
    return HistoryTrace(*result[:9], FrameHistory(*result[9:]))
