"""Fused TGS substeps on standalone, environment-major contact ports."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_apply_normal_impulse import kernel as tgs_apply_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_impulse import kernel as tgs_normal_impulse
from neuron_sim.solver.tgs.tgs_normal_mass import kernel as tgs_normal_mass
from neuron_sim.solver.tgs.tgs_normal_velocity import kernel as tgs_normal_velocity
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding

BINDING = Binding('tgs_dynamic_islands',
                  ('xpos', 'xquat', 'linear', 'angular', 'inv_mass', 'inv_inertia', 'body', 'anchor',
                   'normal', 'gap0', 'valid', 'timestep'),
                  ('body_island', 'row_island', 'arm', 'gap', 'normal_velocity', 'impulse',
                   'xpos', 'xquat', 'linear', 'angular'))
DynamicIslandTrace = namedtuple('DynamicIslandTrace', BINDING.writes)


def _fill(cx, rows, width, value=0.):
    tile = cx.temp(rows, width)
    cx.issue('fill', tile, tile, value)
    return tile


def _masked_copy(cx, dst, src, predicate):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), predicate)


def _gather(cx, source, edges):
    width = source.shape[1]
    result = _fill(cx, len(edges), 2 * width)
    for row, ends in enumerate(edges):
        for side, masks in enumerate(ends):
            dst = result.rows(row, 1).cols(side * width, width)
            for index, mask in enumerate(masks):
                _masked_copy(cx, dst, source.rows(index, 1), mask)
    return result


def _topology(cx, mass, inertia, body):
    count = mass.shape[0]
    bits = cx.binary('mask_bits', inertia, 0x7fffffff)
    mobile = cx.binary('mask_bits', mass, 0x7fffffff)
    one = _fill(cx, count, 1, 1.)
    for col in range(9):
        cx.issue('copy_if', mobile, one, bits.cols(col))
    cx.release(bits)
    ids = cx.temp(count, 1)
    matches = []
    for index in range(count):
        cx.issue('fill', ids.rows(index, 1), ids.rows(index, 1), float(index))
        diff = cx.binary('offset', body, -float(index))
        cx.issue('mask_bits', diff, diff, 0x7fffffff)
        matches.append(cx.binary('le', diff, 0.))
        cx.release(diff)
    edges = [[[mask.rows(row, 1).cols(side) for mask in matches] for side in range(2)]
             for row in range(body.shape[0])]
    seeds = cx.select(mobile, ids, -1.)
    _math._release(cx, ids, one)
    return mobile, seeds, edges, matches


def _islands(cx, seeds, edges, valid):
    """Replace every occurrence of the larger representative, never the fixed sentinel."""
    labels = cx.binary('copy', seeds)
    ones = _fill(cx, labels.shape[0], 1, 1.)
    for row, ends in enumerate(edges):
        pair = _gather(cx, labels, [ends])
        left, right = pair.cols(0), pair.cols(1)
        greater = cx.binary('greater', left, right)
        low = cx.select(greater, right, left)
        high = cx.select(greater, left, right)
        dynamic = cx.binary('ge', low, 0.)
        merge = cx.select(valid.rows(row, 1), dynamic, 0.)
        key = cx.select(merge, high, -2.)
        replace = cx.binary('mul_rows', ones, key)
        cx.issue('sub', replace, labels, replace)
        cx.issue('mask_bits', replace, replace, 0x7fffffff)
        cx.issue('le', replace, replace, 0.)
        value = cx.binary('mul_rows', ones, low)
        cx.issue('copy_if', labels, value, replace)
        _math._release(cx, pair, greater, low, high, dynamic, merge, key, replace, value)
    pair = _gather(cx, labels, edges)
    left, right = pair.cols(0), pair.cols(1)
    greater = cx.binary('greater', left, right)
    owner = cx.select(greater, left, right)
    rows = cx.select(valid, owner, -1.)
    _math._release(cx, ones, pair, greater, owner)
    return labels, rows


def _arms(cx, quat, anchor, edges):
    pair = _gather(cx, quat, edges)
    arms = []
    for side in range(2):
        matrix = _math.emit_quat_to_mat(cx, pair.cols(side * 4, 4))
        arms.append(_math.emit_mat_vec(cx, matrix, anchor.cols(side * 3, 3)))
        cx.release(matrix)
    result = _math._join(cx, *arms)
    _math._release(cx, pair, *arms)
    return result


def _scan(cx, edges, linear, angular, mass, inertia, arm, normal, active, target, effective, iterations):
    """Disjoint islands commute; interleave their stable slot subsequences without sorting."""
    impulse = _fill(cx, len(edges), 1)
    for _ in range(iterations):
        for row, ends in enumerate(edges):
            lever, direction, enabled, goal, weight, old, masses, tensors = (
                tile.rows(row, 1) for tile in (arm, normal, active, target, effective, impulse, mass, inertia))
            velocity = _gather(cx, linear, [ends])
            spin = _gather(cx, angular, [ends])
            speed = tgs_normal_velocity.emit(cx, velocity, spin, lever, direction, enabled)
            new, change = tgs_normal_impulse.emit(cx, speed, goal, weight, old, enabled)
            cx.issue('copy', old, new)
            next_v, next_w = tgs_apply_normal_impulse.emit(cx, velocity, spin, masses, tensors, lever,
                                                          direction, change, enabled)
            for side, masks in enumerate(ends):
                for index, mask in enumerate(masks):
                    _masked_copy(cx, linear.rows(index, 1), next_v.cols(side * 3, 3), mask)
                    _masked_copy(cx, angular.rows(index, 1), next_w.cols(side * 3, 3), mask)
            _math._release(cx, velocity, spin, speed, new, change, next_v, next_w)
    return impulse


def _advance(cx, quat, displacement, linear, angular, mobile, duration):
    ones = _fill(cx, linear.shape[0], 1, 1.)
    dt = cx.binary('mul_rows', ones, duration)
    cx.release(ones)
    moved = _math.emit_scale_add(cx, displacement, dt, linear)
    _masked_copy(cx, displacement, moved, mobile)
    axis, speed = emit_normalize3(cx, angular)
    angle = cx.binary('mul', speed, dt)
    delta = _math.emit_axis_angle_to_quat(cx, axis, angle)
    product = _math.emit_quat_mul(cx, delta, quat)
    rotated = _math._normalize_quat(cx, product)
    turning = cx.select(mobile, speed, 0.)
    _masked_copy(cx, quat, rotated, turning)
    _math._release(cx, dt, moved, axis, speed, angle, delta, product, rotated, turning)


def emit(cx, xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid,
         timestep, iterations):
    count, slots, steps = xpos.shape[0], *valid.shape
    outputs = [cx.temp(size, steps * width, nl.int32 if index < 2 else nl.float32)
               for index, (size, width) in enumerate(((count, 1), (slots, 1), (slots, 6), (slots, 1),
                                                      (slots, 1), (slots, 1), (count, 3), (count, 4),
                                                      (count, 3), (count, 3)))]
    quat, velocity, spin = (cx.binary('copy', field) for field in (xquat, linear, angular))
    displacement = _fill(cx, count, 3)
    duration = cx.binary('scale', timestep, 1. / steps)
    inverse = emit_recip(cx, duration)
    minus = _fill(cx, slots, 1, -1.)
    rate = cx.binary('mul_rows', minus, inverse)
    ids = cx.binary('copy', body)
    mobile, seeds, edges, matches = _topology(cx, inv_mass, inv_inertia, ids)
    _math._release(cx, ids, minus, inverse)
    mass, inertia = (_gather(cx, field, edges) for field in (inv_mass, inv_inertia))
    used = _fill(cx, slots, 1)
    one = _fill(cx, slots, 1, 1.)
    for step in range(steps):
        cx.issue('copy_if', used, one, valid.cols(step))
    local = _fill(cx, slots, 6)
    _masked_copy(cx, local, anchor, used)
    _math._release(cx, used, one)
    initial = _arms(cx, quat, local, edges)
    zero = _fill(cx, slots, 6)
    for step in range(steps):
        labels, owners = _islands(cx, seeds, edges, valid.cols(step))
        active = cx.binary('ge', owners, 0.)
        current = _arms(cx, quat, local, edges) if step else initial
        motion = _gather(cx, displacement, edges)
        change = cx.binary('sub', current, initial)
        cx.issue('add', motion, motion, change)
        relative = cx.binary('sub', motion.cols(3, 3), motion.cols(0, 3))
        direction = _fill(cx, slots, 3)
        _masked_copy(cx, direction, normal, active)
        offset = _math.emit_dot3(cx, direction, relative)
        gap = cx.select(active, gap0, 0.)
        cx.issue('add', gap, gap, offset)
        arm = _fill(cx, slots, 6)
        _masked_copy(cx, arm, current, active)
        if step:
            cx.release(current)
        pair_v, pair_w = (_gather(cx, field, edges) for field in (velocity, spin))
        incoming = tgs_normal_velocity.emit(cx, pair_v, pair_w, arm, direction, active)
        response, effective = tgs_normal_mass.emit(cx, arm, zero, mass, inertia, direction, active)
        target = cx.binary('mul', gap, rate)
        impulse = _scan(cx, edges, velocity, spin, mass, inertia, arm, direction, active, target,
                        effective, iterations)
        _advance(cx, quat, displacement, velocity, spin, mobile, duration)
        position = cx.binary('add', xpos, displacement)
        fields = (labels, owners, arm, gap, incoming, impulse, position, quat, velocity, spin)
        for dst, field in zip(outputs, fields, strict=True):
            width = field.shape[1]
            cx.issue('copy', dst.cols(step * width, width), field)
        _math._release(cx, *fields[:7], active, motion, change, relative, direction, offset, pair_v, pair_w,
                       response, effective, target)
    _math._release(cx, quat, velocity, spin, displacement, duration, rate, mobile, seeds, *matches,
                   mass, inertia, local, initial, zero)
    return outputs


def build(m=None, G=1, *, nbody=2, nslot=1, steps=1, iterations=1):
    if m is not None:
        return m.cache((__name__, G, nbody, nslot, steps, iterations),
                       lambda: build(G=G, nbody=nbody, nslot=nslot, steps=steps, iterations=iterations))
    if any(type(size) is not int or size < 1 for size in (nbody, nslot, steps, iterations)):
        raise ValueError('expected positive integer capacities and sweep count')
    cx = _conv.Context(G)
    inputs = [cx.temp(nbody, width) for width in (3, 4, 3, 3, 1, 9)]
    inputs.append(cx.temp(nslot, 2, nl.int32))
    inputs.extend(cx.temp(nslot, width) for width in (6, 3, 1))
    inputs.extend((cx.temp(nslot, steps, nl.int32), cx.temp(1, 1)))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, iterations))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0, valid, timestep):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor,
                                       normal, gap0, valid, timestep)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            target = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[index])
            result.append(target)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                           for dtype in dtypes[:len(inputs)]))


def tgs_dynamic_islands(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, normal, gap0,
                        valid, timestep, iterations):
    nenv, nslot, steps = valid.shape
    nbody = xpos.shape[1]
    if not nslot:
        body, anchor, normal, gap0, valid = (np.pad(field, [(0, 0), (0, 1)] + [(0, 0)] * (field.ndim - 2))
                                            for field in (body, anchor, normal, gap0, valid))
    data = SimpleNamespace(nenv=nenv, xpos=xpos, xquat=xquat, linear=linear, angular=angular, inv_mass=inv_mass,
                           inv_inertia=inv_inertia, body=body, anchor=anchor, normal=normal, gap0=gap0, valid=valid,
                           timestep=np.full(nenv, timestep, np.float32))
    kernel = build(nbody=nbody, nslot=max(nslot, 1), steps=steps, iterations=iterations)
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(data)]
    tails = ((nbody,), (nslot,), (nslot, 2, 3), (nslot,), (nslot,), (nslot,),
             (nbody, 3), (nbody, 4), (nbody, 3), (nbody, 3))
    if not nenv:
        return DynamicIslandTrace(*(np.empty((0, size, steps, *tail), np.int32 if index < 2 else np.float32)
                                    for index, (size, *tail) in enumerate(tails)))
    return DynamicIslandTrace(*(np.concatenate(parts).reshape(-1, max(1, size), steps, *tail)[:nenv, :size]
                                for parts, (size, *tail) in zip(zip(*batches, strict=True), tails, strict=True)))
