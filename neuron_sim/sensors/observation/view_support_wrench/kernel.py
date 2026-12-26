"""Runtime grouping and plane projection of measured point wrenches."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class SupportWrench(NamedTuple):
    force: np.ndarray
    moment: np.ndarray
    normal_load: np.ndarray
    center: np.ndarray
    tangent: np.ndarray
    residual: np.ndarray
    center_valid: np.ndarray
    count: np.ndarray


BINDING = Binding('view_support_wrench', ('pos', 'channel_force', 'torque', 'group', 'origin', 'quat', 'valid'),
                  SupportWrench._fields)
_Data = make_data_class((*BINDING.reads, *BINDING.writes))


def _repeat(cx, source, rows):
    result = cx.temp(rows, source.shape[1])
    for row in range(rows):
        cx.issue('copy', result.rows(row, 1), source)
    return result


def _transport(cx):
    fields = cx.fields
    readings = fields['pos'], fields['channel_force'], fields['torque']
    channels = readings[0].shape[0]
    active = cx.binary('copy', fields['valid'])
    for reading in readings:
        finite = cx.binary('mask_bits', reading, 0x7f800000)
        cx.issue('lt', finite, finite, float('inf'))
        whole = cx.temp(channels, 1)
        cx.issue('min_cols', whole, finite)
        cx.issue('mul', active, active, whole)
        cx.release(whole)
        cx.release(finite)
    mask = cx.temp(channels, 3)
    for col in range(3):
        cx.issue('copy', mask.cols(col), active)
    arm, force, torque = (cx.select(mask, reading, 0.) for reading in readings)
    cx.release(mask)
    origins = _repeat(cx, fields['origin'], channels)
    cx.issue('sub', arm, arm, origins)
    cx.release(origins)
    moment = _math.emit_cross(cx, arm, force)
    cx.release(arm)
    cx.issue('add', moment, torque, moment)
    cx.release(torque)
    return force, moment, active


def _grouped(cx, groups):
    force, moment, active = _transport(cx)
    ids = cx.fields['group']
    channels = ids.shape[0]
    totals = cx.temp(groups, 7)
    cx.issue('fill', totals, totals, 0.)
    selected = cx.temp(channels, 7)
    for index in range(groups):
        member = selected.cols(6)
        cx.issue('ge', member, ids, index)
        below = cx.binary('lt', ids, index + 1)
        cx.issue('mul', member, member, below)
        cx.release(below)
        cx.issue('mul', member, member, active)
        cx.issue('fill', selected.cols(0, 6), selected.cols(0, 6), 0.)
        for col in range(3):
            cx.issue('copy_if', selected.cols(col), force.cols(col), member)
            cx.issue('copy_if', selected.cols(3 + col), moment.cols(col), member)
        total = totals.rows(index, 1)
        for channel in range(channels):
            cx.issue('add', total, total, selected.rows(channel, 1))
    for tile in (selected, force, moment, active):
        cx.release(tile)
    return totals


def emit(cx, ngroup):
    totals = _grouped(cx, ngroup)
    rotation = _math.emit_quat_to_mat(cx, cx.fields['quat'])
    planes = _repeat(cx, rotation, ngroup)
    cx.release(rotation)
    force = _math.emit_mat_t_vec(cx, planes, totals.cols(0, 3))
    moment = _math.emit_mat_t_vec(cx, planes, totals.cols(3, 3))
    cx.release(planes)
    count = cx.temp(ngroup, 1, nl.int32)
    cx.issue('copy', count, totals.cols(6))
    cx.release(totals)
    normal = cx.binary('copy', force.cols(2))
    magnitude = cx.binary('mask_bits', normal, 0x7fffffff)
    supported = cx.temp(ngroup, 1, nl.int32)
    zero = cx.binary('fill', normal, 0.)
    cx.issue('greater', supported, magnitude, zero)
    cx.release(magnitude)
    inverse = emit_recip_or(cx, normal, supported, 0.)
    center = cx.binary('fill', moment, 0.)
    offset = cx.binary('mul', moment.cols(1), inverse)
    cx.issue('neg', offset, offset)
    cx.issue('copy_if', center.cols(0), offset, supported)
    cx.issue('mul', offset, moment.cols(0), inverse)
    cx.issue('copy_if', center.cols(1), offset, supported)
    cx.release(offset)
    cx.release(inverse)
    tangent = cx.binary('copy', force)
    cx.issue('copy', tangent.cols(2), zero)
    cx.release(zero)
    residual = _math.emit_cross(cx, center, force)
    cx.issue('sub', residual, moment, residual)
    cx.fields.update(force=force, moment=moment, normal_load=normal, center=center, tangent=tangent,
                     residual=residual, center_valid=supported, count=count)


def build(nchannel, ngroup, G=1):
    """Specialize only the two capacities and the physical batch width."""
    if any(type(size) is not int or size < 1 for size in (nchannel, ngroup)):
        raise ValueError('expected positive channel and group capacities')
    cx = _conv.Context(G)
    sizes = ((nchannel, 3),) * 3 + ((nchannel, 1), (1, 3), (1, 4), (nchannel, 1))
    for name, shape in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('group', 'valid') else nl.float32)
    emit(cx, ngroup)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(pos, channel_force, torque, group, origin, quat, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((pos, channel_force, torque, group, origin, quat, valid)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    inputs = tuple(np.int32 if name in ('group', 'valid') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], inputs)


def view_support_wrench(pos, force, torque, group, origin, quat, *, ngroup, valid=None):
    """Run the standalone float32 view, accepting shared or per-environment metadata."""
    pos, force, torque, origin, quat = map(np.asarray, (pos, force, torque, origin, quat))
    if pos.ndim != 3 or pos.shape[-1] != 3 or force.shape != pos.shape or torque.shape != pos.shape:
        raise ValueError('expected point vectors of shape (env, channel, 3)')
    nenv, channels = pos.shape[:2]
    if origin.shape != (nenv, 3) or quat.shape != (nenv, 4):
        raise ValueError('expected one origin and quaternion per environment')
    if any(array.dtype != np.float32 for array in (pos, force, torque, origin, quat)):
        raise TypeError('expected float32 inputs')
    if not np.isfinite(origin).all() or not (abs((quat * quat).sum(axis=1) - 1) <= 16 * np.finfo(np.float32).eps).all():
        raise ValueError('expected finite origins and unit quaternions')
    if isinstance(ngroup, bool) or not isinstance(ngroup, (int, np.integer)) or ngroup < 0:
        raise ValueError('expected nonnegative group count')
    ngroup = int(ngroup)
    group = np.asarray(group)
    valid = np.ones(channels, bool) if valid is None else np.asarray(valid)
    if group.dtype.kind not in 'iu' or valid.dtype != np.bool_:
        raise TypeError('expected integer group and boolean valid')
    if any(array.shape not in ((channels,), (nenv, channels)) for array in (group, valid)):
        raise ValueError('expected shared or per-environment channel metadata')
    group = np.broadcast_to(group, pos.shape[:2])
    valid = np.broadcast_to(valid, pos.shape[:2])
    invalid_id = valid & ((group < 0) | (group >= ngroup))
    if invalid_id.any() and (np.isfinite(pos[invalid_id]).all(axis=1) & np.isfinite(force[invalid_id]).all(axis=1)
                             & np.isfinite(torque[invalid_id]).all(axis=1)).any():
        raise IndexError('active group ID out of range')
    shape = (nenv, ngroup)
    vector = (*shape, 3)
    outputs = SupportWrench(*(np.empty(size, np.float32) for size in (vector, vector, shape, vector, vector, vector)),
                            np.empty(shape, bool), np.empty(shape, int))
    if not nenv or not ngroup:
        return outputs
    if not channels:
        channels = 1
        pos = force = torque = np.zeros((nenv, 1, 3), np.float32)
        group = np.zeros((nenv, 1), np.int32)
        valid = np.zeros((nenv, 1), bool)
    data = _Data(nenv, np.float32, pos, force, torque, group, origin, quat, valid, *outputs)
    result = build(channels, ngroup).simulate(data)
    return SupportWrench(*(getattr(result, field) for field in BINDING.writes))
