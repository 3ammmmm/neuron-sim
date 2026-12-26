"""Transactional rigid reset with runtime environment and free-body masks."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, JointType, make_data_class

BINDING = Binding('rigid_scene_reset',
                  ('body_mask', 'env_mask', 'rotation', 'translation', 'pivot', 'linear', 'angular', 'qpos', 'qvel'),
                  ('qpos', 'qvel', 'committed', 'bad_value'))
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


def _mask(ids, size):
    if ids is None:
        return np.ones(size, bool)
    if isinstance(ids, (list, tuple)) and any(isinstance(item, (bool, np.bool_)) for item in ids):
        raise ValueError('boolean IDs are invalid')
    values = np.asarray(ids)
    if values.ndim != 1 or (values.size and values.dtype.kind not in 'iu'):
        raise ValueError('expected an integer ID vector')
    if any(int(value) < 0 or int(value) >= size for value in values):
        raise IndexError('ID outside model or batch')
    result = np.zeros(size, bool)
    result[values.astype(np.int64)] = True
    return result


def bind(model, qpos, qvel, *, rotation, translation, pivot=None, linear=None, angular=None,
         env_ids=None, body_ids=None):
    """Pack rigid scene reset arguments without selecting or transforming any state values."""
    if qpos.ndim != 2:
        raise ValueError('expected two-dimensional qpos')
    nenv = len(qpos)
    if (qpos.shape != (nenv, model.nq) or qvel.shape != (nenv, model.nv)
            or qpos.dtype != np.float32 or qvel.dtype != np.float32):
        raise ValueError('expected float32 (E,nq) and (E,nv) state')
    rows = _mask(env_ids, nenv)
    free = np.zeros(model.nbody, bool)
    free[model.jnt_bodyid[model.jnt_type == JointType.FREE]] = True
    bodies = free if body_ids is None else _mask(body_ids, model.nbody)
    if not nenv and any(bodies & ~free):
        raise ValueError('only free root bodies can be reset')

    def field(value, width=3):
        value = np.asarray(value)
        if value.shape not in ((width,), (nenv, width)) or value.dtype != np.float32:
            raise ValueError('transform shape or precision mismatch')
        return np.broadcast_to(value, (nenv, width))

    optional = [field(value if value is not None else np.zeros(3, np.float32)) for value in (pivot, linear, angular)]
    return _Data(nenv, np.float32, np.broadcast_to(bodies, (nenv, model.nbody)), rows,
                 field(rotation, 4), field(translation), *optional, qpos, qvel,
                 np.zeros(nenv, bool), np.zeros(nenv, bool))


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, op=nl.is_finite, data=src)
        elif kind == 'maximum':
            nisa.tensor_reduce(dst=dst, data=src, op=nl.max, axis=(3,), engine=nisa.vector_engine)
        elif kind in ('all_roots', 'any_root'):
            op = nl.min if kind == 'all_roots' else nl.max
            nisa.tensor_reduce(dst=dst, data=src, op=op, axis=(2, 3), engine=nisa.vector_engine)
        elif kind == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(2, dst.shape[2]), engine=nisa.vector_engine)
        elif kind == 'commit':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        else:
            _conv.execute_ops(slots, (instruction,))


def _issue(cx, kind, dst, src, mask=None):
    cx.ops.append((kind, dst.ref(), src.ref(), None if mask is None else mask.ref()))
    cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1


def _finite(cx, good, value, *, sanitize=False):
    flags = cx.temp(*value.shape)
    _issue(cx, 'finite', flags, value)
    reduced = cx.temp(*good.shape)
    cx.issue('min_cols', reduced, flags)
    cx.issue('mul', good, good, reduced)
    result = cx.select(flags, value, 0.) if sanitize else None
    _math._release(cx, flags, reduced)
    return result


def _unit(cx, good, quat):
    magnitude = cx.binary('abs', quat)
    peak = cx.temp(*good.shape)
    _issue(cx, 'maximum', peak, magnitude)
    cx.release(magnitude)
    positive = cx.binary('ge', peak, 2.**-149)
    cx.issue('mul', good, good, positive)
    safe = cx.select(positive, peak, 1.)
    small, large = cx.binary('lt', safe, 2.**-100), cx.binary('ge', safe, 2.**100)
    factor = cx.binary('fill', safe, 2.**64)
    scale = cx.select(small, factor, 1.)
    cx.issue('fill', factor, factor, 2.**-64)
    cx.issue('copy_if', scale, factor, large)
    cx.issue('mul', safe, safe, scale)
    scaled = _math._scale(cx, scale, quat)
    _math._release(cx, peak, positive, factor, small, large, scale)
    inverse = emit_recip(cx, safe)
    bounded = _math._scale(cx, inverse, scaled)
    _math._release(cx, safe, scaled, inverse)
    result = _math._normalize_quat(cx, bounded)
    cx.release(bounded)
    return result


def emit(cx, model):
    """Compute candidates across roots, then gate both state fields on group validity."""
    fields = cx.fields
    roots = [(int(model.jnt_bodyid[joint]), int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))
             for joint in np.flatnonzero(model.jnt_type == JointType.FREE)]
    count = len(roots)
    committed, bad = fields['committed'], fields['bad_value']
    other = cx.binary('copy', fields['body_mask'])
    for body, _, _ in roots:
        cx.issue('fill', other.cols(body), other.cols(body), 0.)
    invalid = cx.temp(1, 1)
    _issue(cx, 'maximum', invalid, other)
    cx.release(other)
    if not count:
        cx.issue('copy', bad, invalid)
        cx.issue('fill', committed, committed, 0.)
        cx.release(invalid)
        return

    def expand(tile):
        result = cx.temp(count, tile.shape[1])
        _issue(cx, 'expand', result, tile)
        return result

    selected = cx.temp(count, 1)
    pose, speed = cx.temp(count, 7), cx.temp(count, 6)
    for index, (body, address, dof) in enumerate(roots):
        cx.issue('mul', selected.rows(index, 1), fields['env_mask'], fields['body_mask'].cols(body))
        cx.issue('copy', pose.rows(index, 1), fields['qpos'].cols(address, 7))
        cx.issue('copy', speed.rows(index, 1), fields['qvel'].cols(dof, 6))

    valid = cx.temp(1, 1)
    cx.issue('fill', valid, valid, 1.)
    transform = {name: _finite(cx, valid, fields[name], sanitize=True)
                 for name in ('rotation', 'translation', 'pivot', 'linear', 'angular')}
    delta = _unit(cx, valid, transform['rotation'])
    rotation = expand(delta)
    good = expand(valid)
    _math._release(cx, valid, delta)
    raw_pose, raw_speed = pose, speed
    pose = _finite(cx, good, raw_pose, sanitize=True)
    speed = _finite(cx, good, raw_speed, sanitize=True)
    _math._release(cx, raw_pose, raw_speed)
    original = _unit(cx, good, pose.cols(3, 4))
    product = _math.emit_quat_mul(cx, rotation, original)
    orientation = _math._normalize_quat(cx, product)
    cx.issue('copy', pose.cols(3, 4), orientation)
    inverse = _math.emit_quat_inv(cx, orientation)
    _math._release(cx, original, product, orientation)

    center = expand(transform['pivot'])
    offset = cx.binary('sub', pose.cols(0, 3), center)
    radius = _math.emit_rotate(cx, offset, rotation)
    cx.release(offset)
    shifted = cx.binary('add', transform['pivot'], transform['translation'])
    origin = expand(shifted)
    cx.issue('add', pose.cols(0, 3), origin, radius)
    _math._release(cx, center, shifted, origin)

    spin = expand(transform['angular'])
    drift = expand(transform['linear'])
    _math._release(cx, *transform.values())
    velocity = _math.emit_rotate(cx, speed.cols(0, 3), rotation)
    transport = _math.emit_cross(cx, spin, radius)
    cx.issue('add', velocity, velocity, drift)
    cx.issue('add', speed.cols(0, 3), velocity, transport)
    local = _math.emit_rotate(cx, spin, inverse)
    cx.issue('add', speed.cols(3, 3), speed.cols(3, 3), local)
    _math._release(cx, rotation, radius, spin, drift, velocity, transport, inverse, local)
    _finite(cx, good, pose)
    _finite(cx, good, speed)

    allowed = cx.select(selected, good, 1.)
    success, active = cx.temp(1, 1), cx.temp(1, 1)
    _issue(cx, 'all_roots', success, allowed)
    _issue(cx, 'any_root', active, selected)
    cx.issue('lt', invalid, invalid, 1.)
    cx.issue('mul', success, success, invalid)
    cx.release(invalid)
    cx.issue('lt', bad, success, 1.)
    cx.issue('mul', committed, active, success)
    cx.issue('mul_rows', selected, selected, success)
    for index, (_, address, dof) in enumerate(roots):
        mask = selected.rows(index, 1)
        _issue(cx, 'commit', fields['qpos'].cols(address, 7), pose.rows(index, 1), mask)
        _issue(cx, 'commit', fields['qvel'].cols(dof, 6), speed.rows(index, 1), mask)
    _math._release(cx, good, allowed, active, success, selected, pose, speed)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, G):
    cx = _conv.Context(G)
    reads = BINDING.reads if model.nq else ('body_mask',)
    writes = BINDING.writes if model.nq else BINDING.writes[2:]
    widths = dict(body_mask=model.nbody, rotation=4, translation=3, pivot=3, linear=3, angular=3,
                  qpos=model.nq, qvel=model.nv)
    integer = ('body_mask', 'env_mask', 'committed', 'bad_value')
    for name in reads + BINDING.writes[2:]:
        cx.fields[name] = cx.temp(1, int(widths.get(name, 1)), nl.int32 if name in integer else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    ninputs = len(reads)
    cx.instructions['DMA'] = ninputs + len(outputs)

    @nki.jit
    def kernel(body_mask, env_mask=None, rotation=None, translation=None, pivot=None, linear=None, angular=None,
               qpos=None, qvel=None):
        inputs = (body_mask, env_mask, rotation, translation, pivot, linear, angular, qpos, qvel)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(ninputs):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    types = tuple(np.int32 if name in integer else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:ninputs], types, input_names=reads, output_names=writes)


def unpack(data):
    if data.bad_value.any():
        raise ValueError('invalid body selection, selected state, transform or transformed state')
    return data.qpos, data.qvel, data.committed


def rigid_scene_reset(model, qpos, qvel, **kwargs):
    data = bind(model, qpos, qvel, **kwargs)
    return unpack(_conv.run_segment(model, data, BINDING.segment)[0])
