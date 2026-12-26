# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: resident path masks; batched addTendon/addExternal.
"""External tendon wrenches from caller-supplied path snapshots."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives import prim_rsqrt
from neuron_sim.types import Binding, TendonType, WrapType

OPERATOR = Operator(
    name="post_tendon_path_force",
    summary="External body wrenches of spatial tendons, from wrap-point path snapshots and tendon forces.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_post_tendon_path_force', ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos',
                                             'ten_frc', 'subtree_com'), ('cfrc_ext',))


def _equal(cx, tile, value):
    lower = cx.binary('ge', tile, value)
    upper = cx.binary('le', tile, value)
    cx.issue('mul', lower, lower, upper)
    cx.release(upper)
    return lower


def _shift(cx, tile, amount):
    """Move point-row flags with zero extension at either end."""
    result = cx.binary('fill', tile, 0.)
    count = tile.shape[0] - abs(amount)
    if count > 0:
        cx.issue('copy', result.rows(max(0, amount), count), tile.rows(max(0, -amount), count))
    return result


def _repeat(cx, row, count):
    result = cx.temp(count, row.shape[1])
    cx.issue('copy', result.rows(0, 1), row)
    filled = 1
    while filled < count:
        chunk = min(filled, count - filled)
        cx.issue('copy', result.rows(filled, chunk), result.rows(0, chunk))
        filled += chunk
    return result


def _label_path(cx, model, tendon, start, number, objects, load, bodies, incoming):
    """Advance a one-hot cursor; tag reached points and their incoming edges."""
    size = objects.shape[0]
    end = cx.binary('add', start, number)
    cursor, valid = cx.temp(size, 1), cx.temp(size, 1)
    magnitude = cx.binary('abs', load)
    loaded = cx.binary('ge', magnitude, 2.**-149)
    cx.release(magnitude)
    for index in range(size):
        at = _equal(cx, start, index)
        cx.issue('mul', cursor.rows(index, 1), at, loaded)
        cx.release(at)
        cx.issue('ge', valid.rows(index, 1), end, index + 1)
    cx.release(loaded)
    cx.release(end)
    first = True
    branch = _repeat(cx, load, size)
    begin = int(model.tendon_adr[tendon])
    for wrap in range(begin, begin + int(model.tendon_num[tendon])):
        kind, obj = model.wrap_type[wrap], model.wrap_objid[wrap]
        if kind == WrapType.PULLEY:
            advanced = _shift(cx, cursor, 1)
            cx.release(cursor)
            cursor = advanced
            cx.release(branch)
            scaled = cx.binary('scale', load, 1. / float(model.wrap_prm[wrap]))
            branch = _repeat(cx, scaled, size)
            cx.release(scaled)
            first = True
            continue
        site = kind == WrapType.SITE
        body = int(model.site_bodyid[obj] if site else model.geom_bodyid[obj])
        take = cx.binary('mul', cursor, valid)
        if not site:
            match = _equal(cx, objects, int(obj))
            next_valid = _shift(cx, valid, -1)
            cx.issue('mul', take, take, match)
            cx.issue('mul', take, take, next_valid)
            cx.release(match)
            cx.release(next_valid)
        label = cx.binary('fill', take, body)
        cx.issue('copy_if', bodies, label, take)
        if not first:
            cx.issue('copy_if', incoming, branch, take)
        advanced = _shift(cx, take, 1)
        if not site:
            cx.issue('copy_if', bodies, label, advanced)
            cx.issue('copy_if', incoming, branch, advanced)
            after_pair = _shift(cx, advanced, 1)
            cx.release(advanced)
            cx.issue('sub', cursor, cursor, take)
            cx.issue('add', after_pair, after_pair, cursor)
            advanced = after_pair
        cx.release(cursor)
        cx.release(label)
        cx.release(take)
        cursor = advanced
        first = False
    cx.release(cursor)
    cx.release(branch)
    cx.release(valid)


def emit(cx, model, ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com):
    """Borrow point-major snapshot tiles; return an owned torque:force body table."""
    result = cx.temp(model.nbody, 6)
    cx.issue('fill', result, result, 0.)
    tendons = [index for index, kind in enumerate(model.tendon_type) if kind != TendonType.FIXED]
    if not tendons or wrap_xpos.shape[0] < 2:
        return result
    size = wrap_xpos.shape[0]
    bodies, incoming = cx.temp(size, 1), cx.temp(size, 1)
    cx.issue('fill', bodies, bodies, -1.)
    cx.issue('fill', incoming, incoming, 0.)
    for tendon in tendons:
        _label_path(cx, model, tendon, ten_wrapadr.rows(tendon, 1), ten_wrapnum.rows(tendon, 1), wrap_obj,
                    ten_frc.rows(tendon, 1), bodies, incoming)

    edges = size - 1
    tagged = cx.binary('ge', bodies, 0)
    points = cx.temp(size, 3)
    cx.issue('fill', points, points, 0.)
    for axis in range(3):
        cx.issue('copy_if', points.cols(axis), wrap_xpos.cols(axis), tagged)
    cx.release(tagged)
    delta = cx.binary('sub', points.rows(1, edges), points.rows(0, edges))
    total = _math.emit_dot3(cx, delta, delta)
    nonzero = cx.binary('ge', total, prim_rsqrt._MIN_NONTINY_SUM)
    safe = cx.select(nonzero, total, 1.)
    inverse = prim_rsqrt.emit_rsqrt(cx, safe)
    cx.release(total)
    cx.release(safe)
    direction = _math._scale(cx, inverse, delta)
    cx.release(delta)
    cx.release(inverse)
    difference = cx.binary('sub', bodies.rows(1, edges), bodies.rows(0, edges))
    same = _equal(cx, difference, 0)
    cx.release(difference)
    cx.issue('lt', same, same, 1.)
    cx.issue('mul', nonzero, nonzero, same)
    cx.release(same)
    force = _math._scale(cx, incoming.rows(1, edges), direction)
    cx.release(incoming)
    cx.release(direction)
    net = cx.temp(size, 3)
    cx.issue('fill', net, net, 0.)
    for axis in range(3):
        cx.issue('copy_if', net.rows(1, edges).cols(axis), force.cols(axis), nonzero)
    cx.release(nonzero)
    cx.release(force)
    outgoing = cx.binary('copy', net.rows(1, edges))
    cx.issue('sub', net.rows(0, edges), net.rows(0, edges), outgoing)
    cx.release(outgoing)

    moving = set()
    for tendon in tendons:
        begin = int(model.tendon_adr[tendon])
        for wrap in range(begin, begin + int(model.tendon_num[tendon])):
            kind, obj = model.wrap_type[wrap], model.wrap_objid[wrap]
            if kind != WrapType.PULLEY:
                moving.add(int(model.site_bodyid[obj] if kind == WrapType.SITE else model.geom_bodyid[obj]))
    for body in sorted(moving - {0}):
        mask = _equal(cx, bodies, body)
        arm = _repeat(cx, subtree_com.rows(int(model.body_rootid[body]), 1), size)
        cx.issue('sub', arm, points, arm)
        moment = _math.emit_cross(cx, arm, net)
        cx.release(arm)
        wrench = cx.temp(size, 6)
        cx.issue('fill', wrench, wrench, 0.)
        for offset, source in ((0, moment), (3, net)):
            for axis in range(3):
                cx.issue('copy_if', wrench.cols(offset + axis), source.cols(axis), mask)
        target = result.rows(body, 1)
        for row in range(size):
            cx.issue('add', target, target, wrench.rows(row, 1))
        cx.release(wrench)
        cx.release(moment)
        cx.release(mask)
    cx.release(bodies)
    cx.release(points)
    cx.release(net)
    return result


def build(model, G=1):
    """Standalone tensor ports; no Data fields or segment registration required."""
    cx = _conv.Context(G)
    tendons = len(model.tendon_type)
    points = 2 * len(model.wrap_type)
    sizes = [(tendons, 1), (tendons, 1), (points, 1), (points, 3), (tendons, 1), (model.nbody, 3)]
    indices = [index for index, (rows, _) in enumerate(sizes) if rows]
    fields = [cx.temp(*sizes[index], nl.int32 if index < 3 else nl.float32) for index in indices]
    inputs = dict(zip(indices, fields, strict=True))
    output = emit(cx, model, *(inputs.get(index) for index in range(6))).slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    ports = len(fields)
    cx.instructions['DMA'] += ports + 1

    @nki.jit
    def kernel(ten_wrapadr, ten_wrapnum=None, wrap_obj=None, wrap_xpos=None, ten_frc=None, subtree_com=None):
        sources = (ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, ten_frc, subtree_com)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(ports):
            nisa.dma_copy(dst=slots[index], src=sources[index])
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[output])
        return out

    return _conv.Kernel(BINDING.segment, tuple(BINDING.reads[index] for index in indices), BINDING.writes,
                        G, cx.instructions, cx.peak, kernel, shapes[:ports],
                        tuple(np.int32 if index < 3 else np.float32 for index in indices))
