"""Moving-frame observations from a batch of world-space snapshots."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('relative_observation',
                  ('xpos', 'xquat', 'linvel', 'angvel', 'ref_id', 'body_id', 'body_valid', 'reset'),
                  ('obs', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


class RelativeObservation(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    linvel: np.ndarray
    angvel: np.ndarray
    valid: np.ndarray
    obs: np.ndarray


def _ids(name, values, lower, upper, shape=None):
    values = np.asarray(values)
    if values.ndim != 1 or (shape is not None and values.shape != shape):
        raise ValueError(f'invalid {name} shape')
    if values.dtype.kind not in 'iu' and (values.size or shape is not None):
        raise ValueError(f'{name} must contain integers')
    if (values < lower).any() or (values >= upper).any():
        raise IndexError(f'{name} out of range')
    return values.astype(np.int32, copy=False)


def bind(xpos, xquat, linvel, angvel, ref_id, body_id, *, body_valid=None, reset_ids=()):
    """Validate logical indices before narrowing; pack only the per-frame reset bits."""
    if xpos.ndim != 3 or xpos.shape[-1] != 3 or xpos.dtype != np.float32:
        raise ValueError('xpos must be a float32 (E, B, 3) array')
    nenv, nbody, _ = xpos.shape
    for field, width in ((xquat, 4), (linvel, 3), (angvel, 3)):
        if field.shape != (nenv, nbody, width) or field.dtype != xpos.dtype:
            raise ValueError('inconsistent body state shape or precision')
    ref_id = _ids('ref_id', ref_id, -1, nbody, (nenv,))
    body_id = _ids('body_id', body_id, 0, nbody, (nenv,))
    reset = np.zeros(nenv, bool)
    reset[_ids('reset_ids', reset_ids, 0, nenv)] = True
    if body_valid is None:
        body_valid = np.ones((nenv, nbody), bool)
    if body_valid.shape != (nenv, nbody) or body_valid.dtype != np.bool_:
        raise ValueError('body_valid must be a boolean (E, B) array')
    return _Data(nenv, np.float32, xpos, xquat, linvel, angvel, ref_id, body_id, body_valid, reset,
                 np.empty((nenv, 13), np.float32), np.empty(nenv, bool))


def _select_pair(cx, nbody):
    fields = cx.fields
    ids = cx.temp(2, 1, nl.int32)
    cx.issue('copy', ids.rows(0, 1), fields['ref_id'])
    cx.issue('copy', ids.rows(1, 1), fields['body_id'])
    present = cx.binary('ge', ids, 0)
    upper = cx.binary('lt', ids, nbody)
    cx.issue('mul', present, present, upper)
    pair = gather.emit(cx, present, ids, fields['xpos'], fields['xquat'], fields['linvel'], fields['angvel'],
                       fields['body_valid'])
    cx.release(ids)
    cx.release(upper)
    cx.release(present)
    pos, quat, linear, angular, mask = pair
    world = cx.binary('lt', fields['ref_id'], 0)
    legal = cx.binary('ge', fields['ref_id'], -1)
    cx.issue('mul', world, world, legal)
    cx.release(legal)
    one = cx.binary('fill', world, 1.)
    ok = cx.binary('copy', mask)
    cx.release(mask)
    cx.issue('copy_if', quat.rows(0, 1).cols(0), one, world)
    cx.issue('copy_if', ok.rows(0, 1), one, world)
    cx.release(one)
    cx.release(world)
    clean = []
    for field in (pos, quat, linear, angular):
        finite = cx.temp(*field.shape)
        cx.ops.append(('finite', finite.ref(), field.ref(), None))
        cx.instructions['Scalar'] += 1
        all_finite = cx.temp(2, 1)
        cx.issue('min_cols', all_finite, finite)
        cx.issue('mul', ok, ok, all_finite)
        clean.append(cx.select(finite, field, 0.))
        cx.release(field)
        cx.release(all_finite)
        cx.release(finite)
    magnitude = cx.binary('abs', clean[1])
    zero = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    empty = cx.temp(2, 1)
    cx.issue('min_cols', empty, zero)
    cx.issue('lt', empty, empty, 1.)
    cx.issue('mul', ok, ok, empty)
    cx.release(zero)
    cx.release(empty)
    valid = fields['valid']
    cx.issue('mul', valid, ok.rows(0, 1), ok.rows(1, 1))
    cx.release(ok)
    clear = cx.binary('lt', fields['reset'], 1)
    cx.issue('mul', valid, valid, clear)
    cx.release(clear)
    return clean


def emit(cx, model, constants=()):
    """Rows 0 and 1 are the reference and target; velocities refer to body origins."""
    pos, quat, linear, angular = _select_pair(cx, model)
    inverse = _math.emit_quat_inv(cx, quat.rows(0, 1))
    relative = _math.emit_quat_mul(cx, inverse, quat.rows(1, 1))
    cx.release(quat)

    def difference(pair):
        return cx.binary('sub', pair.rows(1, 1), pair.rows(0, 1))

    offset = difference(pos)
    cx.release(pos)
    transport = _math.emit_cross(cx, angular.rows(0, 1), offset)
    velocity = difference(linear)
    cx.release(linear)
    cx.issue('sub', velocity, velocity, transport)
    cx.release(transport)
    spin = difference(angular)
    cx.release(angular)
    obs = cx.fields['obs']
    cx.issue('fill', obs, obs, 0.)
    for start, source in ((0, offset), (3, relative), (7, velocity), (10, spin)):
        value = source if start == 3 else _math.emit_rotate(cx, source, inverse)
        for axis in range(value.shape[1]):
            cx.issue('copy_if', obs.cols(start + axis), value.cols(axis), cx.fields['valid'])
        if value != source:
            cx.release(value)
        cx.release(source)
    cx.release(inverse)


def _lower(slots, ops):
    for instruction in ops:
        op, dst, src, _ = instruction
        if op == 'finite':
            nisa.activation(dst=_conv._view(slots, dst), op=nl.is_finite, data=_conv._view(slots, src))
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m, G=1):
    """Specialize only on body count and physical batch width."""
    nbody = getattr(m, 'nbody', m)
    if nbody < 1:
        raise ValueError('a physical batch requires at least one body')
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads[:4], (3, 4, 3, 3), strict=True):
        cx.fields[name] = cx.temp(nbody, width)
    for name in BINDING.reads[4:]:
        cx.fields[name] = cx.temp(nbody if name == 'body_valid' else 1, 1, nl.int32)
    cx.fields['obs'] = cx.temp(1, 13)
    cx.fields['valid'] = cx.temp(1, 1, nl.int32)
    emit(cx, nbody)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(BINDING.reads) + len(BINDING.writes)

    @nki.jit
    def kernel(xpos, xquat, linvel, angvel, ref_id, body_id, body_valid, reset):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((xpos, xquat, linvel, angvel, ref_id, body_id, body_valid, reset)):
            nisa.dma_copy(dst=slots[index], src=field)
        gather.execute_ops(slots, ops, _lower)
        obs = nl.ndarray(shapes[8], nl.float32, buffer=nl.shared_hbm)
        valid = nl.ndarray(shapes[9], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=obs, src=slots[8])
        nisa.dma_copy(dst=valid, src=slots[9])
        return obs, valid

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:8], (np.float32,) * 4 + (np.int32,) * 4)


def unpack(obs, valid):
    return RelativeObservation(obs[:, :3], obs[:, 3:7], obs[:, 7:10], obs[:, 10:], valid, obs)


def relative_observation(xpos, xquat, linvel, angvel, ref_id, body_id, *, body_valid=None, reset_ids=()):
    data = bind(xpos, xquat, linvel, angvel, ref_id, body_id, body_valid=body_valid, reset_ids=reset_ids)
    if data.nenv:
        data = build(xpos.shape[1]).simulate(data)
    return unpack(data.obs, data.valid)
