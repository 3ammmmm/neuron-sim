"""Raw modulo encoder samples and coupled implicit drives in one NKI launch."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding, make_data_class


class EncoderState(NamedTuple):
    count: np.ndarray
    turns: np.ndarray
    zero: np.ndarray
    time: np.ndarray
    valid: np.ndarray
    lost: np.ndarray


class EncoderResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    position_valid: np.ndarray
    velocity_valid: np.ndarray
    ambiguous: np.ndarray
    infeasible: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    state: EncoderState


_PREV = tuple('prev_' + name for name in EncoderState._fields)
_NEXT = tuple('next_' + name for name in EncoderState._fields)
BINDING = Binding('pd_encoder_unwrap', (
    'count', 'time', 'modulus', 'direction', 'speed_min', 'speed_max', 'missing', 'rezero', 'enabled',
    'inertia', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied', 'timestep', 'force_min', 'force_max',
    *_PREV), (*EncoderResult._fields[:-1], *_NEXT, 'failed', 'range_error'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_BITS = {'missing', 'rezero', 'enabled', 'prev_valid', 'prev_lost', 'next_valid', 'next_lost',
         'position_valid', 'velocity_valid', 'ambiguous', 'infeasible', 'failed', 'range_error'}
_INT = _BITS | {'count', 'direction', 'modulus', 'prev_zero', 'prev_count', 'prev_turns',
                'next_zero', 'next_count', 'next_turns'}
_BASE = 65536


def _seed(cx, value):
    return cx.binary('recip_exact', value)


def _nearest(cx, value):
    """Round a signed quotient of magnitude below 2**23 to an integer."""
    rounded = cx.temp(*value.shape, nl.int32)
    cx.issue('copy', rounded, value)
    result = cx.binary('copy', rounded)
    cx.release(rounded)
    return result


def _advance(cx, words, keep, increment):
    """Propagate signed carry through three unsigned limbs and a signed high limb."""
    op = cx.binary
    result = cx.temp(*words.shape)
    carry = increment
    for index in range(4):
        value = op('add', op('mul', keep, words.cols(index)), carry)
        if index < 3:
            nearest = _nearest(cx, op('scale', value, 1. / _BASE))
            residual = op('sub', value, op('scale', nearest, float(_BASE)))
            borrow = op('lt', residual, 0.)
            carry = op('sub', nearest, borrow)
            value = op('add', residual, op('scale', borrow, float(_BASE)))
        cx.issue('copy', result.cols(index), value)
    turns = result.cols(3)
    for index in (2, 1, 0):
        turns = op('add', op('scale', turns, float(_BASE)), result.cols(index))
    return result, turns


def _measure(cx, fields):
    """Correct the nearest wrap quotient against the lower bound in tick space.

    Both adjacent branches are checked before testing the inclusive upper bound.
    The modulus and interval bounds fit 23 bits, so even a one-turn correction
    can be decided using exact integer-valued float32 candidates.
    """
    op, select = cx.binary, cx.select
    count, now, modulus, sign = (fields[name] for name in BINDING.reads[:4])
    now = op('mul_rows', op('fill', count, 1.), now)
    reset = fields['rezero']
    retain = op('lt', reset, .5)
    anchor = op('mul', retain, fields['prev_valid'])
    lost = op('mul', retain, fields['prev_lost'])
    previous = select(anchor, fields['prev_time'], 0.)
    finite = op('le', op('abs', now), float(np.finfo(np.float32).max))
    fresh = op('mul', finite, op('lt', fields['missing'], .5))
    fresh = op('mul', fresh, op('lt', lost, .5))
    fresh = op('mul', fresh, op('mul', op('ge', count, 0.), op('greater', modulus, count)))
    fresh = op('mul', fresh, select(anchor, op('greater', now, previous), 1.))
    pair = op('mul', fresh, anchor)
    dt = select(pair, op('sub', now, previous), 1.)
    scale = op('mul', pair, op('mul', dt, modulus))
    lower = op('mul', fields['speed_min'], scale)
    upper = op('mul', fields['speed_max'], scale)
    bounds_ok = op('mul', op('ge', lower, -8388608.), op('le', upper, 8388608.))
    raw = op('mul', sign, select(pair, op('sub', count, fields['prev_count']), 0.))
    inverse = emit_recip(cx, modulus, seed=_seed, steps=0)
    wraps = _nearest(cx, op('mul', op('sub', lower, raw), inverse))
    candidate = op('add', raw, op('mul', wraps, modulus))
    below = op('greater', lower, candidate)
    above = op('le', op('greater', lower, op('sub', candidate, modulus)), 0.)
    wraps = op('add', wraps, op('sub', below, above))
    delta = op('add', raw, op('mul', wraps, modulus))
    ambiguous = op('mul', pair, op('le', op('greater', op('add', delta, modulus), upper), 0.))
    infeasible = op('mul', pair, op('greater', delta, upper))
    lost = op('add', lost, op('add', ambiguous, infeasible))
    keep = op('mul', anchor, op('lt', lost, .5))
    accepted = op('mul', fresh, op('lt', lost, .5))
    velocity = op('mul', accepted, anchor)
    words, turns = _advance(cx, fields['prev_turns'], keep, op('mul', velocity, op('mul', sign, wraps)))
    origin = select(retain, fields['prev_zero'], -1.)
    origin = select(op('mul', accepted, op('lt', origin, 0.)), count, origin)
    ticks = op('add', op('mul', turns, modulus), op('sub', count, origin))
    radians = op('scale', inverse, float(np.float32(2 * np.pi)))
    pos = op('mul', select(accepted, op('mul', sign, ticks), 0.), radians)
    vel = emit_div(cx, op('mul', select(velocity, delta, 0.), radians), dt, seed=_seed, steps=0)
    return dict(qpos=pos, qvel=vel, position_valid=accepted, velocity_valid=velocity, ambiguous=ambiguous,
                infeasible=infeasible, next_count=select(accepted, count, op('mul', keep, fields['prev_count'])),
                next_turns=words, next_zero=origin, next_time=select(accepted, now, select(keep, previous, 0.)),
                next_valid=select(accepted, accepted, keep), next_lost=lost, range_error=op('lt', bounds_ok, .5))


def _solve(cx, inertia, rhs, diagonal=None):
    matrix = cx.binary('copy', inertia)
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            pivot = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', pivot, pivot, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)
    cx.release(matrix)
    return failed


def _release_scratch(cx, retained):
    for slot in set(range(len(cx.shapes))) - cx.free - retained:
        rows, width = cx.shapes[slot][2:]
        cx.release(_conv.Tile(slot, 0, rows, 0, width))


def emit(cx, model, constants):
    """Emit a resident step; lower the resulting stream with _chol.execute_ops."""
    resident = set(range(len(cx.shapes))) - cx.free
    op, select = cx.binary, cx.select
    fields = {name: op('copy', cx.fields[name]) if name in _INT else cx.fields[name] for name in BINDING.reads}
    outputs = _measure(cx, fields)
    active = op('mul', fields['enabled'], outputs['velocity_valid'])
    for name, tile in outputs.items():
        cx.issue('copy', cx.fields[name], tile)
    _release_scratch(cx, resident | {active.slot})
    kp, kd = (select(active, fields[name], 0.) for name in ('kp', 'kd'))
    dt, load, inertia = (fields[name] for name in ('timestep', 'qfrc_applied', 'inertia'))
    error = op('sub', op('sub', fields['target_qpos'], cx.fields['qpos']), op('mul', dt, cx.fields['qvel']))
    rate = op('sub', fields['target_qvel'], cx.fields['qvel'])
    free = op('add', op('mul', kp, error), op('mul', kd, rate))
    drag = op('mul', dt, op('add', kd, op('mul', dt, kp)))
    implicit = op('add', free, load)
    failed = _solve(cx, inertia, implicit, drag)
    force = op('sub', free, op('mul', drag, implicit))
    low, high = fields['force_min'], fields['force_max']
    clipped = select(op('greater', low, force), low, force)
    applied = select(active, select(op('greater', clipped, high), high, clipped), 0.)
    acceleration = op('add', applied, load)
    bad = _solve(cx, inertia, acceleration)
    cx.issue('copy', cx.fields['unlimited_force'], force)
    cx.issue('copy', cx.fields['actuator_force'], applied)
    cx.issue('copy', cx.fields['qacc'], acceleration)
    cx.issue('copy', cx.fields['failed'], select(bad, bad, failed))
    _release_scratch(cx, resident)


def build(m=None, G=1, *, nv=None):
    if m is not None:
        return m.cache((__name__, G, nv), lambda: build(G=G, nv=m.nv if nv is None else nv))
    if nv is None or nv < 1:
        raise ValueError('expected a positive axis count')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        width = nv if name == 'inertia' else 4 if name.endswith('_turns') else 1
        rows = 1 if name in ('failed', 'time') else nv
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in _INT else nl.float32)
    emit(cx, m, ())
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(count, time, modulus, direction, speed_min, speed_max, missing, rezero, enabled, inertia,
               target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, force_min, force_max,
               prev_count, prev_turns, prev_zero, prev_time, prev_valid, prev_lost):
        inputs = (count, time, modulus, direction, speed_min, speed_max, missing, rezero, enabled, inertia,
                  target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, force_min, force_max,
                  prev_count, prev_turns, prev_zero, prev_time, prev_valid, prev_lost)
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dtypes)], dtypes)


def bind(count, time, modulus, direction, zero, speed_min, speed_max, *, inertia, target_qpos, target_qvel,
         kp, kd, qfrc_applied, timestep, force_min, force_max, state=None, missing=False, rezero=False, enabled=True):
    """Pack raw samples; the four turn words are little-endian with a signed high word."""
    count, time, inertia = map(np.asarray, (count, time, inertia))
    shape = count.shape
    if count.ndim != 2 or inertia.shape != (*shape, shape[1]) or time.shape != shape[:1]:
        raise ValueError('expected batched counts, time and square inertia')
    if time.dtype != np.float32 or inertia.dtype != np.float32 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected float32 times and symmetric float32 inertia')

    def integer(value):
        array = np.asarray(value)
        if array.dtype.kind not in 'iu' or (array > np.iinfo(np.int64).max).any():
            raise ValueError('expected integer encoder data representable in int64')
        return np.broadcast_to(array.astype(np.int64), shape)

    count, modulus, direction, zero = map(integer, (count, modulus, direction, zero))
    if ((modulus < 2) | (modulus > 2**23) | (zero < 0) | (zero >= modulus)).any():
        raise ValueError('invalid modulus or zero code')
    if ((direction != 1) & (direction != -1)).any():
        raise ValueError('invalid direction')
    count = count.copy()
    count[(count < np.iinfo(np.int32).min) | (count > np.iinfo(np.int32).max)] = -1
    masks = [np.broadcast_to(value, shape) for value in (missing, rezero, enabled)]
    if any(mask.dtype != bool for mask in masks):
        raise ValueError('expected boolean masks')
    timestep = np.asarray(timestep, np.float32)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    timestep = np.broadcast_to(timestep, (shape[0], 1))
    values = (speed_min, speed_max, target_qpos, target_qvel, kp, kd, qfrc_applied, timestep, force_min, force_max)
    lower, upper, goal, rate, kp, kd, load, dt, low, high = (
        np.broadcast_to(np.asarray(value, np.float32), shape) for value in values)
    if not (np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)).all():
        raise ValueError('expected finite ordered speed bounds')
    if ((kp < 0) | (kd < 0) | (dt <= 0) | (low > high)).any():
        raise ValueError('invalid drive parameters')
    if state is None:
        state = EncoderState(np.zeros_like(count), np.zeros_like(count), zero, np.zeros(shape, np.float32),
                             np.zeros(shape, bool), np.zeros(shape, bool))
    for field, dtype in zip(state, (np.int64, np.int64, np.int64, np.float32, bool, bool), strict=True):
        if field.shape != shape or field.dtype != dtype:
            raise ValueError('incompatible encoder state')
    limbs = np.ascontiguousarray(state.turns, dtype='<i8').view('<u2').reshape(*shape, 4)
    words = limbs.astype(np.int32)
    words[..., 3] = limbs[..., 3].view('<i2')
    inputs = (count, time, modulus, direction, lower, upper, *masks, inertia, goal, rate, kp, kd, load, dt, low, high,
              state.count, words, state.zero, state.time, state.valid, state.lost)
    outputs = []
    for name in BINDING.writes:
        size = words.shape if name == 'next_turns' else shape[:1] if name == 'failed' else shape
        outputs.append(np.empty(size, bool if name in _BITS else np.int64 if name in _INT else np.float32))
    return _Data(shape[0], np.float32, *inputs, *outputs)


def unpack(data):
    """Restore the logical state from the kernel's output words."""
    if data.range_error.any():
        raise ValueError('interval exceeds exact tick range')
    if data.failed.any():
        raise ValueError('expected positive definite inertia')
    words = np.ascontiguousarray(data.next_turns, dtype='<u2')
    turns = words.view('<i8').reshape(data.count.shape)
    limit = np.iinfo(np.int64).max // data.modulus - 1
    if ((turns > limit) | (turns < -limit)).any():
        raise ValueError('unwrapped count exceeds int64 range')
    state = EncoderState(data.next_count, turns, data.next_zero, data.next_time, data.next_valid, data.next_lost)
    return EncoderResult(*(getattr(data, name) for name in EncoderResult._fields[:-1]), state)


def step(*args, **kwargs):
    """Simulate one float32 encoder frame and return the next history."""
    data = bind(*args, **kwargs)
    return unpack(build(nv=data.count.shape[1]).simulate(data))
