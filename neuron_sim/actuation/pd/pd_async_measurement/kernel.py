"""Fused causal sample selection and force-limited implicit feedback."""

from dataclasses import dataclass, field
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.types import Binding, make_data_class


class Samples(NamedTuple):
    value: np.ndarray
    time: np.ndarray
    confidence: np.ndarray | float = 1.
    valid: np.ndarray | bool = True
    max_age: np.ndarray | float = np.inf
    available: np.ndarray | bool = True


class History(NamedTuple):
    value: np.ndarray
    time: np.ndarray
    confidence: np.ndarray


class StepResult(NamedTuple):
    qpos: np.ndarray
    qvel: np.ndarray
    qpos_valid: np.ndarray
    qvel_valid: np.ndarray
    unlimited_force: np.ndarray
    actuator_force: np.ndarray
    qacc: np.ndarray
    state: tuple[History, History]


@dataclass(frozen=True)
class Layout:
    nv: int
    position: tuple[int, int]
    velocity: tuple[int, int]
    _cache: dict = field(default_factory=dict, compare=False, init=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


_STREAMS = ('position', 'velocity')
_INPUTS = ('inertia', 'target_qpos', 'target_qvel', 'kp', 'kd', 'qfrc_applied', 'timestep',
           'force_min', 'force_max', 'enabled')
_PACKETS = Samples._fields + ('now',) + tuple('old_' + name for name in History._fields)
BINDING = Binding('pd_async_measurement',
                  _INPUTS + tuple(f'{stream}_{name}' for stream in _STREAMS for name in _PACKETS),
                  StepResult._fields[:-1] + tuple(f'{stream}_next_{name}' for stream in _STREAMS
                                                for name in History._fields) + ('failed',))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _within(cx, stamp, now, limit):
    age = cx.binary('sub', now, stamp)
    late = cx.binary('greater', stamp, now)
    expired = cx.binary('greater', age, limit)
    cx.issue('add', late, late, expired)
    cx.issue('le', late, late, 0.)
    cx.release(age)
    cx.release(expired)
    return late


def _align(cx, stream, channel, packets):
    fields = cx.fields
    readings, times, weights, valid, limit, available, now, *old = (
        fields[f'{stream}_{name}'] for name in _PACKETS)
    history = [fields[f'{stream}_next_{name}'] for name in History._fields]
    for dest, previous in zip(history, old, strict=True):
        cx.issue('copy', dest, previous)
    value, time, confidence = history
    axes, sources = time.shape
    zero = cx.temp(axes, sources)
    cx.issue('fill', zero, zero, 0.)
    for packet in range(packets):
        reading, stamp, weight, ok = (tile.cols(packet * sources, sources)
                                      for tile in (readings, times, weights, valid))
        accept = _within(cx, stamp, now, limit)
        cx.issue('mul', accept, accept, available)
        cx.issue('mul', accept, accept, ok)
        for candidate in (reading, stamp, weight):
            exponent = cx.binary('mask_bits', candidate, 0x7f800000)
            cx.issue('lt', exponent, exponent, 3.4e38)
            cx.issue('mul', accept, accept, exponent)
            cx.release(exponent)
        for left, right in ((weight, zero), (stamp, time)):
            newer = cx.binary('greater', left, right)
            cx.issue('mul', accept, accept, newer)
            cx.release(newer)
        for dest, candidate in zip(history, (reading, stamp, weight), strict=True):
            cx.issue('copy_if', dest, candidate, accept)
        cx.release(accept)

    live = _within(cx, time, now, limit)
    cx.issue('mul', live, live, available)
    cx.issue('greater', zero, confidence, zero)
    cx.issue('mul', live, live, zero)
    weight = cx.select(live, confidence, 0.)
    total = cx.temp(axes, 1)
    cx.issue('sum_cols', total, weight)
    present = fields[channel + '_valid']
    cx.issue('fill', present, present, 0.)
    cx.issue('greater', present, total, present)
    inverse = emit_recip_or(cx, total, present, 0.)
    cx.issue('mul', weight, weight, value)
    cx.issue('sum_cols', fields[channel], weight)
    cx.issue('mul', fields[channel], fields[channel], inverse)
    for tile in (live, zero, weight, total, inverse):
        cx.release(tile)


def _solve(cx, rhs, diagonal=None):
    matrix = cx.binary('copy', cx.fields['inertia'])
    if diagonal is not None:
        for axis in range(matrix.shape[0]):
            entry = matrix.rows(axis, 1).cols(axis)
            cx.issue('add', entry, entry, diagonal.rows(axis, 1))
    inverse, failed = _chol.emit_factor(cx, matrix)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.issue('copy_if', cx.fields['failed'], failed, failed)
    for tile in (matrix, inverse, failed):
        cx.release(tile)


def emit(cx, model, constants=()):
    fields = cx.fields
    _align(cx, 'position', 'qpos', model.position[1])
    _align(cx, 'velocity', 'qvel', model.velocity[1])
    active = cx.binary('mul', fields['qpos_valid'], fields['qvel_valid'])
    cx.issue('mul', active, active, fields['enabled'])
    kp = cx.select(active, fields['kp'], 0.)
    kd = cx.select(active, fields['kd'], 0.)
    dt, load = fields['timestep'], fields['qfrc_applied']
    raw, force, accel = (fields[name] for name in ('unlimited_force', 'actuator_force', 'qacc'))
    cx.issue('sub', raw, fields['target_qpos'], fields['qpos'])
    cx.issue('mul', accel, dt, fields['qvel'])
    cx.issue('sub', raw, raw, accel)
    cx.issue('mul', raw, raw, kp)
    cx.issue('sub', accel, fields['target_qvel'], fields['qvel'])
    cx.issue('mul', accel, accel, kd)
    cx.issue('add', raw, raw, accel)
    diagonal = cx.binary('mul', dt, kp)
    cx.issue('add', diagonal, diagonal, kd)
    cx.issue('mul', diagonal, diagonal, dt)
    cx.release(kp)
    cx.release(kd)
    cx.issue('fill', fields['failed'], fields['failed'], 0.)
    cx.issue('add', accel, raw, load)
    _solve(cx, accel, diagonal)
    cx.issue('mul', accel, diagonal, accel)
    cx.issue('sub', raw, raw, accel)
    cx.release(diagonal)
    cx.issue('copy', accel, raw)
    for bound, left, right in (('force_min', fields['force_min'], accel), ('force_max', accel, fields['force_max'])):
        clip = cx.binary('greater', left, right)
        cx.issue('copy_if', accel, fields[bound], clip)
        cx.release(clip)
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, accel, active)
    cx.release(active)
    cx.issue('add', accel, force, load)
    _solve(cx, accel)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    axes = model.nv
    widths = {'inertia': axes}
    for stream in _STREAMS:
        sources, packets = getattr(model, stream)
        for name in _PACKETS:
            widths[f'{stream}_{name}'] = sources * (max(1, packets) if name in Samples._fields[:4] else 1)
        for name in History._fields:
            widths[f'{stream}_next_{name}'] = sources
    names = BINDING.reads + BINDING.writes
    for name in names:
        cx.fields[name] = cx.temp(1 if name == 'failed' else axes, widths.get(name, 1))
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    start = len(BINDING.reads)
    outputs = tuple(range(start, len(names)))
    masks = tuple(name.endswith(('_valid', '_available')) or name in ('enabled', 'failed') for name in names)
    cx.instructions['DMA'] = len(names)

    @nki.jit
    def kernel(inertia, target_qpos, target_qvel, kp, kd, load, dt, lower, upper, enabled,
               pos, pt, pw, pv, pa, pon, pn, old_pos, old_pt, old_pw,
               vel, vt, vw, vv, va, von, vn, old_vel, old_vt, old_vw):
        inputs = (inertia, target_qpos, target_qvel, kp, kd, load, dt, lower, upper, enabled,
                  pos, pt, pw, pv, pa, pon, pn, old_pos, old_pt, old_pw,
                  vel, vt, vw, vv, va, von, vn, old_vel, old_vt, old_vw)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.int32 if masks[index] else nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    dtypes = tuple(np.int32 if mask else np.float32 for mask in masks[:start])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:start], dtypes)


def prepare(inertia, position, velocity, control_time, target_qpos, target_qvel, kp, kd, qfrc_applied,
            timestep, force_min=-np.inf, force_max=np.inf, enabled=True, *, state=None):
    """Return a static layout and runtime binding; keep every packet in arrival order."""
    mass = np.asarray(inertia, np.float32)
    if mass.ndim != 3 or not np.array_equal(mass, mass.swapaxes(1, 2)):
        raise ValueError('Expected symmetric batched inertia')
    shape = mass.shape[:2]
    nenv, axes = shape
    now = np.broadcast_to(np.asarray(control_time, np.float32), (nenv,))
    if not np.isfinite(now).all():
        raise ValueError('Expected finite control times')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim == 1:
        dt = dt[:, None]
    dt = np.broadcast_to(dt, (nenv, 1))
    controls = (target_qpos, target_qvel, kp, kd, qfrc_applied, dt, force_min, force_max)
    inputs = [mass, *(np.broadcast_to(np.asarray(item, np.float32), shape) for item in controls),
              np.broadcast_to(np.asarray(enabled, bool), shape)]
    if (dt <= 0).any() or (inputs[3] < 0).any() or (inputs[4] < 0).any() or (inputs[7] > inputs[8]).any():
        raise ValueError('Expected positive timestep, nonnegative gains and ordered limits')
    outputs = [np.empty(shape, bool if name.endswith('_valid') else np.float32) for name in BINDING.writes[:7]]
    sizes = []
    for samples, previous in zip((position, velocity), (None, None) if state is None else state, strict=True):
        dims = np.shape(samples.value)
        if len(dims) != 4 or dims[:2] != shape or not dims[2]:
            raise ValueError('Expected (nenv, nv, sources, packets) with positive source count')
        sizes.append(dims[2:])
        slots = dims[:-1]
        if np.asarray(samples.valid).dtype != bool or np.asarray(samples.available).dtype != bool:
            raise ValueError('Expected boolean masks')
        for item, dtype in zip(samples[:4], (np.float32, np.float32, np.float32, bool), strict=True):
            array = np.broadcast_to(np.asarray(item, dtype), dims).swapaxes(-1, -2)
            inputs.append(array if dims[-1] else np.zeros(slots, array.dtype))
        limit = np.broadcast_to(np.asarray(samples.max_age, np.float32), slots)
        if not (limit >= 0).all():
            raise ValueError('Expected nonnegative source lifetimes')
        inputs.extend((limit, np.broadcast_to(samples.available, slots), np.broadcast_to(now[:, None, None], slots)))
        if previous is None:
            previous = History(*(np.full(slots, fill, np.float32) for fill in (0., -np.inf, 0.)))
        if any(item.shape != slots or item.dtype != np.float32 for item in previous):
            raise ValueError('History must match environment, axis, source and precision')
        inputs.extend(previous)
        outputs.extend(np.empty_like(item) for item in previous)
    return Layout(axes, *sizes), _Data(nenv, np.float32, *inputs, *outputs, np.empty(nenv, bool))


def result(data):
    if data.failed.any():
        raise ValueError('Expected positive definite inertia')
    history = tuple(History(*(getattr(data, f'{stream}_next_{name}') for name in History._fields))
                    for stream in _STREAMS)
    return StepResult(*(getattr(data, name) for name in BINDING.writes[:7]), history)


def step(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    return result(build(model).simulate(data))
