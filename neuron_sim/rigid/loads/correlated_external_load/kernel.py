"""Correlated world/body-frame disturbances on caller-owned history tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.actuation.pd.pd_voltage_envelope.kernel import _decay
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, Model, Option, make_data_class


class LoadHistory(NamedTuple):
    common: np.ndarray
    independent: np.ndarray


BINDING = Binding('correlated_external_load',
                  ('common_sample', 'independent_sample', 'dt', 'tau', 'group_id', 'coefficient', 'scale',
                   'body_id', 'direction', 'local_pos', 'local', 'xpos', 'xquat', 'xipos', 'common',
                   'independent', 'valid', 'reset'), ('load', 'common', 'independent'))
Frame = make_data_class((*BINDING.reads, 'load'))
_INTEGER = ('group_id', 'body_id', 'local', 'valid', 'reset')


def _sqrt(cx, value):
    positive = cx.binary('ge', value, 2.**-149)
    safe = cx.select(positive, value, 1.)
    inverse = emit_rsqrt(cx, safe)
    result = cx.binary('mul', value, inverse)
    _math._release(cx, positive, safe, inverse)
    return result


def _advance(cx, name, reset, moving, fresh, retention, gain):
    previous = cx.fields[name]
    sample = cx.fields[name + '_sample']
    count = previous.shape[0]
    state = cx.binary('copy', previous)
    zero = cx.binary('fill', previous, 0.)
    clear = _conv.gather_static(cx, reset, [0] * count)
    cx.issue('copy_if', state, zero, clear)
    kept = cx.binary('mul_rows', state, retention)
    noise = cx.binary('mul_rows', sample, gain)
    cx.issue('add', kept, kept, noise)
    update = _conv.gather_static(cx, moving, [0] * count)
    replace = _conv.gather_static(cx, fresh, [0] * count)
    cx.issue('copy_if', state, kept, update)
    cx.issue('copy_if', state, sample, replace)
    _math._release(cx, zero, clear, kept, noise, update, replace)
    cx.fields[name] = state


def _history(cx, valid):
    fields = cx.fields
    op = cx.binary
    reset = op('copy', fields['reset'])
    cx.issue('mul', reset, reset, valid)
    step = cx.select(valid, fields['dt'], 0.)
    tau = cx.select(valid, fields['tau'], 1.)
    moving = op('ge', step, 2.**-149)
    instant = op('le', tau, 0.)
    fresh = op('mul', instant, moving)
    one = op('fill', tau, 1.)
    safe = cx.select(instant, one, tau)
    exponent = emit_div(cx, step, safe)
    cx.issue('neg', exponent, exponent)
    retention, variance = _decay(cx, exponent)
    cx.issue('add', one, one, retention)
    cx.issue('mul', variance, variance, one)
    gain = _sqrt(cx, variance)
    _math._release(cx, step, tau, instant, one, safe, exponent, variance)
    for name in ('common', 'independent'):
        _advance(cx, name, reset, moving, fresh, retention, gain)
    _math._release(cx, reset, moving, fresh, retention, gain)


def _matches(cx, ids, index):
    mask = cx.binary('ge', ids, index)
    upper = cx.binary('le', ids, index)
    cx.issue('mul', mask, mask, upper)
    cx.release(upper)
    return mask


def _amplitude(cx, slots):
    fields = cx.fields
    weight = fields['coefficient']
    shared = cx.binary('fill', weight, 0.)
    for group in range(fields['common'].shape[0]):
        match = _matches(cx, fields['group_id'], group)
        values = _conv.gather_static(cx, fields['common'], [group] * slots)
        cx.issue('copy_if', shared, values, match)
        _math._release(cx, values, match)
    cx.issue('mul', shared, shared, weight)
    square = cx.binary('mul', weight, weight)
    variance = cx.binary('fill', weight, 1.)
    cx.issue('sub', variance, variance, square)
    private = _sqrt(cx, variance)
    cx.issue('mul', private, private, fields['independent'])
    cx.issue('add', shared, shared, private)
    cx.issue('mul', shared, shared, fields['scale'])
    _math._release(cx, square, variance, private)
    return shared


def emit(cx, model):
    fields = cx.fields
    slots = model.nslot
    valid = cx.binary('copy', fields['valid'])
    _history(cx, valid)
    amplitude = _amplitude(cx, slots)
    active = _conv.gather_static(cx, valid, [0] * slots)
    magnitude = cx.binary('abs', fields['scale'])
    enabled = cx.binary('ge', magnitude, 2.**-149)
    cx.issue('mul', active, active, enabled)
    _math._release(cx, valid, magnitude, enabled)
    displacement = cx.binary('sub', fields['xpos'], fields['xipos'])
    origin, quat = cx.temp(slots, 3), cx.temp(slots, 4)
    for tile in (origin, quat):
        cx.issue('fill', tile, tile, 0.)
    masks = []
    for body in range(1, model.nbody):
        mask = _matches(cx, fields['body_id'], body)
        cx.issue('mul', mask, mask, active)
        masks.append(mask)
        for dest, source in ((origin, displacement), (quat, fields['xquat'])):
            rows = _conv.gather_static(cx, source, [body] * slots)
            for axis in range(dest.shape[1]):
                cx.issue('copy_if', dest.cols(axis), rows.cols(axis), mask)
            cx.release(rows)
    _math._release(cx, active, displacement)
    direction = fields['direction']
    rotated = _math.emit_rotate(cx, direction, quat)
    axis = cx.binary('copy', direction)
    for col in range(3):
        cx.issue('copy_if', axis.cols(col), rotated.cols(col), fields['local'])
    force = _math._scale(cx, amplitude, axis)
    arm = _math.emit_rotate(cx, fields['local_pos'], quat)
    cx.issue('add', arm, origin, arm)
    torque = _math.emit_cross(cx, arm, force)
    wrench = _math._join(cx, force, torque)
    _math._release(cx, origin, quat, amplitude, rotated, axis, force, arm, torque)
    load = cx.temp(model.nbody, 6)
    cx.issue('fill', load, load, 0.)
    for body, mask in enumerate(masks, 1):
        selected = cx.binary('fill', wrench, 0.)
        for col in range(6):
            cx.issue('copy_if', selected.cols(col), wrench.cols(col), mask)
        _conv.scatter_add_static(cx, load, [body] * slots, selected)
        _math._release(cx, selected, mask)
    cx.release(wrench)
    fields['load'] = load


def build(m: Model, G=1) -> _conv.Kernel:
    groups, slots, bodies = m.ngroup, m.nslot, m.nbody
    if min(groups, slots, bodies) < 1:
        raise ValueError('expected positive group, slot and body capacities')
    cx = _conv.Context(G)
    sizes = ((groups, 1), (slots, 1), (1, 1), (1, 1), *((slots, 1),) * 4, (slots, 3), (slots, 3),
             (slots, 1), (bodies, 3), (bodies, 4), (bodies, 3), (groups, 1), (slots, 1), (1, 1), (1, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in _INTEGER else nl.float32)
    emit(cx, m)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes) + len(outputs)

    @nki.jit
    def kernel(common_sample, independent_sample, dt, tau, group_id, coefficient, scale, body_id, direction,
               local_pos, local, xpos, xquat, xipos, common, independent, valid, reset):
        inputs = (common_sample, independent_sample, dt, tau, group_id, coefficient, scale, body_id, direction,
                  local_pos, local, xpos, xquat, xipos, common, independent, valid, reset)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        _conv.execute_ops(tiles, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=tiles[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _INTEGER else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], types)


def bind(common_sample, independent_sample, dt, tau, group_id, coefficient, scale, body_id, direction,
         local_pos, local, xpos, xquat, xipos, history=None, *, valid=None, reset_ids=()):
    """Pack the correlated-load batch without precomputing any device masks or dynamics."""
    nenv, groups = common_sample.shape
    slots, bodies = independent_sample.shape[1], xpos.shape[1]
    if history is None:
        history = LoadHistory(np.zeros_like(common_sample), np.zeros_like(independent_sample))
    shape = (nenv, slots)
    poses = (nenv, bodies, 3)
    for array, expected in ((common_sample, (nenv, groups)), (independent_sample, shape), (dt, (nenv,)),
                            (tau, (nenv,)), (coefficient, shape), (scale, shape), (direction, (*shape, 3)),
                            (local_pos, (*shape, 3)), (xpos, poses), (xquat, (nenv, bodies, 4)), (xipos, poses),
                            (history.common, common_sample.shape), (history.independent, shape)):
        if array.dtype != np.float32 or array.shape != expected:
            raise ValueError('expected matching float32 tables')
    valid = np.ones(nenv, bool) if valid is None else np.asarray(valid)
    if valid.dtype != bool or valid.shape != (nenv,) or local.dtype != bool or local.shape != shape:
        raise ValueError('invalid environment or direction mask')
    if any(array.shape != shape or array.dtype.kind not in 'iu' for array in (group_id, body_id)):
        raise ValueError('expected integer group and body tables')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset indices')
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.intp)] = True
    if any(not np.all(np.isfinite(time[valid]) & (time[valid] >= 0)) for time in (dt, tau)):
        raise ValueError('invalid time')
    active = valid[:, None] & (body_id > 0) & (body_id < bodies) & (scale != 0)
    if np.any(group_id[active] < 0) or np.any(group_id[active] >= groups) or not np.all(abs(coefficient[active]) <= 1):
        raise ValueError('invalid active group or coefficient')
    model = Model(Option(), dict(nbody=bodies, nslot=slots, ngroup=groups), {}, {}, np.float32)
    data = Frame(nenv, np.float32, common_sample, independent_sample, dt, tau, group_id, coefficient, scale,
                 np.clip(body_id, 0, bodies), direction, local_pos, local, xpos, xquat, xipos, *history,
                 valid, reset, np.empty((nenv, bodies, 6), np.float32))
    return model, data


def correlated_external_load(*args, **kwargs):
    model, data = bind(*args, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return result.load, LoadHistory(result.common, result.independent)
