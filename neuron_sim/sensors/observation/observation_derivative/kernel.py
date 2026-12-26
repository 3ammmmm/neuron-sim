"""One device update of a two-slot world-pose history."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.primitives.prim_trig import emit_atan2
from neuron_sim.types import Binding, make_data_class


class DerivativeState(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    time: np.ndarray
    sample_id: np.ndarray
    episode_id: np.ndarray


class DerivativeResult(NamedTuple):
    linvel: np.ndarray
    angvel: np.ndarray
    order: np.ndarray
    used_ids: np.ndarray
    accepted: np.ndarray
    state: DerivativeState


_HISTORY = tuple('history_' + name for name in DerivativeState._fields)
BINDING = Binding('observation_derivative', (*DerivativeState._fields, 'valid', *_HISTORY),
                  (*DerivativeResult._fields[:-1], *_HISTORY))
_Data = make_data_class((*BINDING.reads, *DerivativeResult._fields[:-1]))


def _pair(cx, first, second):
    result = cx.temp(2, first.shape[1])
    cx.issue('copy', result.rows(0, 1), first)
    cx.issue('copy', result.rows(1, 1), second)
    return result


def _choose(cx, mask, yes, no):
    result = cx.binary('copy', no) if isinstance(no, _conv.Tile) else cx.binary('fill', yes, no)
    for column in range(yes.shape[1]):
        cx.issue('copy_if', result.cols(column), yes.cols(column), mask)
    return result


def _rotation(cx, quat, maximum, accepted):
    safe = cx.select(accepted, maximum, 1.)
    large = cx.binary('ge', safe, 2.**125)
    tiny = cx.binary('lt', safe, 2.**-126)
    factor = cx.select(large, cx.binary('fill', safe, 2.**-24), 1.)
    cx.issue('copy_if', factor, cx.binary('fill', safe, 2.**24), tiny)
    scaled = _math._scale(cx, factor, _choose(cx, accepted, quat, 0.))
    unit = _math._scale(cx, emit_recip(cx, cx.binary('mul', safe, factor)), scaled)
    return _math._normalize_quat(cx, unit)


def _rotation_vector(cx, newer, older):
    delta = _math.emit_quat_mul(cx, newer, _math.emit_quat_inv(cx, older))
    magnitude = cx.binary('mask_bits', delta, 0x7fffffff)
    negative = cx.binary('lt', delta, 0.)
    flip = cx.binary('copy', negative.cols(3))
    for column in (2, 1, 0):
        cx.issue('copy_if', flip, negative.cols(column), magnitude.cols(column))
    principal = _choose(cx, flip, cx.binary('neg', delta), delta)
    axis, sine = emit_normalize3(cx, principal.cols(1, 3))
    angle = emit_atan2(cx, sine, magnitude.cols(0))
    return _math._scale(cx, cx.binary('scale', angle, 2.), axis)


def emit(cx):
    """Read resident fields, leaving fresh outputs and caller-owned inputs live."""
    borrowed = set(range(len(cx.shapes))) - cx.free
    pos, quat, time, sample, episode, valid, *history = (cx.fields[name] for name in BINDING.reads)
    difference = cx.binary('abs', cx.binary('sub', episode, history[4]))
    same = cx.temp(1, 1)
    cx.issue('min_cols', same, cx.binary('le', difference, 0.))
    keep = _pair(cx, same, same)
    previous = [_choose(cx, keep, field, empty) for field, empty in zip(history[:4], (0., 0., 0., -1.), strict=True)]
    old_pos, old_quat, old_time, old_ids = previous
    filled = cx.binary('ge', old_ids.cols(3), 0.)
    increasing = cx.binary('greater', time, old_time.rows(0, 1))
    accepted = cx.select(filled.rows(0, 1), increasing, 1.)
    cx.issue('mul', accepted, accepted, valid)
    magnitude = cx.binary('mask_bits', quat, 0x7fffffff)
    for absolute in (cx.binary('mask_bits', time, 0x7fffffff), cx.binary('mask_bits', pos, 0x7fffffff), magnitude):
        finite = cx.binary('lt', absolute, float('inf'))
        for column in range(absolute.shape[1]):
            cx.issue('mul', accepted, accepted, finite.cols(column))
    maximum = cx.binary('copy', magnitude.cols(0))
    for column in range(1, 4):
        value = magnitude.cols(column)
        cx.issue('copy_if', maximum, value, cx.binary('greater', value, maximum))
    accepted = cx.select(maximum, accepted, 0.)
    rotation = _rotation(cx, quat, maximum, accepted)
    advance = _pair(cx, accepted, accepted)
    used = _choose(cx, advance, old_ids, -1.)
    active = cx.binary('mul', filled, advance)
    first, second = active.rows(0, 1), active.rows(1, 1)
    order = cx.binary('add', first, second)

    shifted = [_pair(cx, current, old.rows(0, 1))
               for current, old in zip((pos, rotation, time, sample), previous, strict=True)]
    updated = [_choose(cx, advance, new, old) for new, old in zip(shifted, previous, strict=True)]
    dt = cx.select(active, cx.binary('sub', updated[2], old_time), 1.)
    span = cx.select(second, cx.binary('sub', updated[2].rows(0, 1), old_time.rows(1, 1)), 1.)
    weight = cx.select(second, emit_div(cx, dt.rows(0, 1), span), 0.)
    tiny = cx.binary('lt', dt, 2.**-126)
    scale = cx.select(tiny, cx.binary('fill', dt, 2.**24), 1.)
    inverse = emit_recip(cx, cx.binary('mul', dt, scale))
    velocities = []
    for change in (cx.binary('sub', updated[0], old_pos), _rotation_vector(cx, updated[1], old_quat)):
        numerator = _math._scale(cx, scale, _choose(cx, active, change, 0.))
        rates = _math._scale(cx, inverse, numerator)
        recent = rates.rows(0, 1)
        correction = cx.binary('sub', recent, rates.rows(1, 1))
        extrapolated = _math.emit_scale_add(cx, recent, weight, correction)
        velocities.append(_choose(cx, second, extrapolated, _choose(cx, first, recent, 0.)))

    outputs = (*velocities, order, used, accepted, *updated, cx.binary('copy', episode))
    cx.fields.update(zip(BINDING.writes, outputs, strict=True))
    for slot in set(range(len(cx.shapes))) - borrowed - cx.free - {tile.slot for tile in outputs}:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def build(m=None, G=1):
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G))
    cx = _conv.Context(G)
    for name, width in zip(BINDING.reads, (3, 4, 1, 4, 4, 1, 3, 4, 1, 4, 4), strict=True):
        cx.fields[name] = cx.temp(2 if name in _HISTORY[:4] else 1, width)
    emit(cx)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(pos, quat, time, sample, episode, valid, old_pos, old_quat, old_time, old_sample, old_episode):
        inputs = (pos, quat, time, sample, episode, valid, old_pos, old_quat, old_time, old_sample, old_episode)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)])


def _words(ids, shape):
    if ids.shape != shape or ids.dtype.kind != 'i':
        raise ValueError('expected signed integer IDs matching the batch')
    return np.ascontiguousarray(ids, dtype='<i8').view('<i2').reshape(*shape, 4).astype(np.float32)


def _ids(words):
    return words.astype('<i2').view('<i8')[..., 0]


def pack(pos, quat, time, sample_id, episode_id, state=None, *, valid=None):
    nenv = len(pos)
    batch = (nenv,)
    valid = np.ones(batch, bool) if valid is None else np.asarray(valid)
    if valid.shape != batch or valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity vector')
    if state is None:
        state = DerivativeState(np.zeros((nenv, 2, 3), 'f'), np.zeros((nenv, 2, 4), 'f'), np.zeros((nenv, 2), 'f'),
                                np.full((nenv, 2), -1, np.int64), episode_id)
    for current, old, tail in zip((pos, quat, time), state[:3], ((3,), (4,), ()), strict=True):
        if (current.shape != (*batch, *tail) or old.shape != (nenv, 2, *tail)
                or current.dtype != np.float32 or old.dtype != np.float32):
            raise ValueError('expected matching float32 poses and history')
    sample = _words(sample_id, batch)
    if (sample_id < 0).any():
        raise ValueError('expected nonnegative sample IDs')
    return _Data(nenv, pos.dtype, pos, quat, time, sample, _words(episode_id, batch), valid, *state[:3],
                 _words(state.sample_id, (nenv, 2)), _words(state.episode_id, batch), np.empty_like(pos),
                 np.empty_like(pos), np.empty(batch, np.int64), np.empty((nenv, 2, 4), 'f'), np.empty(batch, bool))


def unpack(data, episode_dtype):
    state = DerivativeState(data.history_pos, data.history_quat, data.history_time, _ids(data.history_sample_id),
                            _ids(data.history_episode_id).astype(episode_dtype))
    return DerivativeResult(data.linvel, data.angvel, data.order, _ids(data.used_ids), data.accepted, state)


def observation_derivative(pos, quat, time, sample_id, episode_id, state=None, *, valid=None, kernel=None):
    """Simulate a float32 frame; supply the same built kernel across updates."""
    data = pack(pos, quat, time, sample_id, episode_id, state, valid=valid)
    return unpack((kernel or build()).simulate(data), episode_id.dtype)
