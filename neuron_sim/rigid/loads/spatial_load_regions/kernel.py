"""Moving box loads with runtime sample ownership and world-frame wrenches."""

from collections import namedtuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('spatial_load_regions',
                  ('step', 'start', 'stop', 'region_pos', 'region_quat', 'inner', 'outer', 'local_force',
                   'body_id', 'local_pos', 'xpos', 'xquat', 'xipos'),
                  ('active', 'region_coord', 'weight', 'point_force', 'xfrc_applied'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
SpatialLoads = namedtuple('SpatialLoads', BINDING.writes)


def bind(step, start, stop, region_pos, region_quat, inner, outer, local_force,
         body_id, local_pos, xpos, xquat, xipos):
    """Validate the complete batch before packing float32 and int32 tiles."""
    nenv, bodies, width = xpos.shape
    if width != 3 or not bodies or step.shape != (nenv,) or start.shape != stop.shape or any(
        table.ndim != 2 or table.shape[0] != nenv for table in (start, body_id)
    ):
        raise ValueError('invalid batch or table shape')
    for table in (step, start, stop, body_id):
        if table.dtype.kind not in 'iu' or not ((table >= -(2**31)) & (table < 2**31)).all():
            raise ValueError('expected integers representable as int32')
    if not (start <= stop).all() or not ((body_id > 0) & (body_id < bodies)).all():
        raise ValueError('invalid interval or non-world body id')
    for shape, fields in ((xpos.shape, (xpos, xipos)), ((nenv, bodies, 4), (xquat,)),
                          (body_id.shape + (3,), (local_pos,)), (start.shape + (4,), (region_quat,)),
                          (start.shape + (3,), (region_pos, inner, outer, local_force))):
        for field in fields:
            if field.shape != shape or field.dtype != np.float32 or not np.isfinite(field).all():
                raise ValueError('expected finite float32 vectors of matching shape')
    if not ((inner >= 0) & (inner < outer)).all():
        raise ValueError('expected 0 <= inner < outer')
    for quat in (xquat, region_quat):
        if not (abs((quat * quat).sum(axis=-1) - 1) <= 16 * np.finfo(np.float32).eps).all():
            raise ValueError('expected unit wxyz quaternions')
    pairs = start.shape + (body_id.shape[1],)
    return _Data(nenv, np.float32, step, start, stop, region_pos, region_quat, inner, outer, local_force,
                 body_id, local_pos, xpos, xquat, xipos, np.empty(start.shape, bool),
                 np.empty((*pairs, 3), np.float32), np.empty(pairs, np.float32), np.empty_like(local_pos),
                 np.empty((nenv, bodies, 6), np.float32))


def _intervals(cx, regions):
    fields = cx.fields
    flag = cx.temp(1, 1, nl.int32)
    for region in range(regions):
        before = []
        for name in ('start', 'stop'):
            bound = fields[name].rows(region, 1)
            cx.ops.append(('time_lt', flag.ref(), fields['step'].ref(), bound.ref()))
            cx.instructions['GpSimd'] += 1
            before.append(cx.binary('copy', flag))
        cx.issue('sub', fields['active'].rows(region, 1), before[1], before[0])
        _math._release(cx, *before)
    cx.release(flag)


def _sample_poses(cx, points, bodies):
    fields = cx.fields
    masks = []
    poses = [cx.temp(points, width) for width in (3, 4, 3)]
    for body in range(1, bodies):
        match = cx.binary('ge', fields['body_id'], body)
        upper = cx.binary('lt', fields['body_id'], body + 1)
        cx.issue('mul', match, match, upper)
        cx.release(upper)
        masks.append(match)
        expanded = _math._join(cx, match, match, match, match)
        for dst, name in zip(poses, ('xpos', 'xquat', 'xipos'), strict=True):
            row = fields[name].rows(body, 1)
            mask = expanded.cols(0, row.shape[1])
            if body == 1:
                cx.issue('mul_rows', dst, mask, row)
            else:
                value = cx.binary('mul_rows', mask, row)
                cx.issue('add', dst, dst, value)
                cx.release(value)
        cx.release(expanded)
    origin, quat, arm = poses
    offset = _math.emit_rotate(cx, fields['local_pos'], quat)
    cx.issue('sub', arm, origin, arm)
    cx.issue('add', arm, arm, offset)
    cx.issue('add', origin, origin, offset)
    _math._release(cx, offset, quat)
    return origin, arm, masks


def _fade(cx, coord, outer, span, inverse, active, weight):
    distance = cx.binary('abs', coord)
    gap = cx.binary('sub', outer, distance)
    cx.release(distance)
    positive = cx.binary('ge', gap, 0.)
    clipped = cx.select(positive, gap, 0.)
    cx.release(positive)
    fraction = cx.binary('mul', clipped, inverse)
    cx.release(clipped)
    transition = cx.binary('greater', span, gap)
    fade = cx.select(transition, fraction, 1.)
    _math._release(cx, transition, fraction, gap)
    cubic = cx.binary('scale', fade, -2.)
    cx.issue('offset', cubic, cubic, 3.)
    cx.issue('mul', fade, fade, fade)
    cx.issue('mul', cubic, fade, cubic)
    cx.release(fade)
    cx.issue('mul', weight, cubic.cols(0), cubic.cols(1))
    cx.issue('mul', weight, weight, cubic.cols(2))
    cx.issue('mul_rows', weight, weight, active)
    cx.release(cubic)


def emit(cx, regions, points, bodies):
    fields = cx.fields
    wrench = fields['xfrc_applied']
    cx.issue('fill', wrench, wrench, 0.)
    if regions:
        _intervals(cx, regions)
    if not points:
        return
    force = fields['point_force']
    cx.issue('fill', force, force, 0.)
    if not regions:
        return
    point, arm, masks = _sample_poses(cx, points, bodies)
    rotation = _math.emit_quat_to_mat(cx, fields['region_quat'])
    world = _math.emit_mat_vec(cx, rotation, fields['local_force'])
    spans = cx.binary('sub', fields['outer'], fields['inner'])
    inverses = emit_recip(cx, spans)
    for region in range(regions):
        indices = (region,) * points
        position = _conv.gather_static(cx, fields['region_pos'], indices)
        cx.issue('sub', position, point, position)
        frame = _conv.gather_static(cx, rotation, indices)
        local = _math.emit_mat_t_vec(cx, frame, position)
        _math._release(cx, frame, position)
        cx.issue('copy', fields['region_coord'].rows(region * points, points), local)
        weight = fields['weight'].rows(region * points, points)
        bounds = [_conv.gather_static(cx, table, indices) for table in (fields['outer'], spans, inverses)]
        _fade(cx, local, *bounds, fields['active'].rows(region, 1), weight)
        _math._release(cx, local, *bounds)
        for axis in range(3):
            term = cx.binary('mul_rows', weight, world.rows(region, 1).cols(axis))
            cx.issue('add', force.cols(axis), force.cols(axis), term)
            cx.release(term)
    _math._release(cx, rotation, world, spans, inverses, point)
    torque = _math.emit_cross(cx, arm, force)
    cx.release(arm)
    loads = _math._join(cx, force, torque)
    cx.release(torque)
    for body, mask in enumerate(masks, 1):
        contributions = _math._scale(cx, mask, loads)
        total = wrench.rows(body, 1)
        for sample in range(points):
            cx.issue('add', total, total, contributions.rows(sample, 1))
        _math._release(cx, contributions, mask)
    cx.release(loads)


def build(regions, points, bodies, G=1):
    """Specialize only table sizes, never the poses, intervals or sample owners."""
    if min(regions, points) < 0 or bodies < 1 or (points and bodies < 2):
        raise ValueError('invalid table dimensions')
    cx = _conv.Context(G)
    inputs = BINDING.reads if regions and points else BINDING.reads[:3] if regions else ()
    pairs = regions * points
    sizes = ((1, 1), (regions, 1), (regions, 1), (regions, 3), (regions, 4), (regions, 3), (regions, 3),
             (regions, 3), (points, 1), (points, 3), (bodies, 3), (bodies, 4), (bodies, 3),
             (regions, 1), (pairs, 3), (pairs, 1), (points, 3), (bodies, 6))
    integers = ('step', 'start', 'stop', 'body_id', 'active')
    for name, size in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        if size[0] and (name in inputs or name in BINDING.writes):
            cx.fields[name] = cx.temp(*size, nl.int32 if name in integers else nl.float32)
    emit(cx, regions, points, bodies)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        for instruction in ops:
            op, dst, left, right = instruction
            if op == 'time_lt':
                nisa.tensor_tensor(dst=_conv._view(slots, dst), data1=_conv._view(slots, left),
                                   data2=_conv._view(slots, right), op=nl.less, engine=nisa.engine.gpsimd)
            else:
                _conv.execute_ops(slots, (instruction,))
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(step, start, stop, region_pos, region_quat, inner, outer, local_force,
               body_id, local_pos, xpos, xquat, xipos):
        return launch((step, start, stop, region_pos, region_quat, inner, outer, local_force,
                       body_id, local_pos, xpos, xquat, xipos))

    @nki.jit
    def intervals(step, start, stop):
        return launch((step, start, stop))

    @nki.jit
    def empty():
        return launch(())

    function = kernel if regions and points else intervals if regions else empty
    types = tuple(np.int32 if name in integers else np.float32 for name in inputs)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        function, shapes[:len(inputs)], types, inputs, writes)


def run(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(data.start.shape[1], data.body_id.shape[1], data.xpos.shape[1]).simulate(data)
    return SpatialLoads(*(getattr(result, name) for name in BINDING.writes))
