"""Implicit PD and inverse dynamics for a runtime batch of dense SPD inertias."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

_MASKS = ('enabled', 'passive', 'feedforward')
BINDING = Binding(
    'pd_inverse_feedforward',
    ('inertia', 'qfrc_bias', 'qpos', 'qvel', 'target_qpos', 'target_qvel', 'target_qacc', 'kp', 'kd',
     'timestep', 'force_min', 'force_max', *_MASKS, 'qfrc_applied'),
    ('feedforward_force', 'unlimited_force', 'qfrc_actuator', 'qacc', 'qpos_error', 'qvel_error', 'qacc_error'),
)
_Data = make_data_class(BINDING.reads + BINDING.writes)


def _solve(cx, matrix, rhs):
    inverse, failed = _chol.emit_factor(cx, matrix)
    cx.release(failed)
    _chol.emit_solve(cx, matrix, inverse, rhs)
    cx.release(inverse)


def emit(cx, model, constants):
    """Keep the original inertia intact for the post-limit response."""
    (mass, bias, pos, vel, goal, speed, accel, kp, kd, dt, low, high, enabled, passive, use_ff, applied) = (
        cx.fields[name] for name in BINDING.reads)
    ff, raw, drive, qacc, pos_err, vel_err, acc_err = (cx.fields[name] for name in BINDING.writes)
    size = mass.shape[0]
    zero = cx.binary('fill', pos, 0.)
    active = cx.binary('copy', enabled)
    cx.issue('copy_if', active, zero, passive)
    factor = cx.temp(size, size)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, factor, size, size, size, 1),
                  _chol._pattern(cx, mass, size, size, size, 1), _chol._pattern(cx, accel, size, size, 0, 1))
    cx.issue('sum_cols', qacc, factor)
    cx.issue('add', qacc, qacc, bias)
    inactive = cx.binary('lt', active, 0.5)
    cx.release(active)
    cx.issue('copy_if', qacc, zero, inactive)
    cx.issue('copy', ff, zero)
    cx.issue('copy_if', ff, qacc, use_ff)

    cx.issue('sub', pos_err, goal, pos)
    cx.issue('mul_rows', qacc, vel, dt)
    cx.issue('sub', pos_err, pos_err, qacc)
    cx.issue('mul', raw, kp, pos_err)
    cx.issue('add', raw, ff, raw)
    cx.issue('sub', vel_err, speed, vel)
    cx.issue('mul', vel_err, kd, vel_err)
    cx.issue('add', raw, raw, vel_err)
    cx.issue('copy_if', raw, zero, inactive)
    diagonal = cx.binary('mul_rows', kp, dt)
    cx.issue('add', diagonal, kd, diagonal)
    cx.issue('mul_rows', diagonal, diagonal, dt)
    cx.issue('copy_if', diagonal, zero, inactive)
    cx.issue('copy', factor, mass)
    for axis in range(size):
        pivot = factor.rows(axis, 1).cols(axis)
        cx.issue('add', pivot, pivot, diagonal.rows(axis, 1))
    load = cx.binary('sub', applied, bias)
    cx.issue('add', qacc, raw, load)
    _solve(cx, factor, qacc)
    cx.issue('mul', qacc, diagonal, qacc)
    cx.release(diagonal)
    cx.issue('sub', raw, raw, qacc)

    cx.issue('copy', drive, raw)
    cx.issue('greater', acc_err, low, raw)
    cx.issue('copy_if', drive, low, acc_err)
    cx.issue('greater', acc_err, raw, high)
    cx.issue('copy_if', drive, high, acc_err)
    cx.issue('copy_if', drive, zero, inactive)
    cx.release(inactive)
    cx.release(zero)
    cx.issue('add', qacc, drive, load)
    cx.release(load)
    cx.issue('copy', factor, mass)
    _solve(cx, factor, qacc)
    cx.release(factor)
    cx.issue('mul_rows', vel_err, qacc, dt)
    cx.issue('add', vel_err, vel, vel_err)
    cx.issue('mul_rows', pos_err, vel_err, dt)
    cx.issue('add', pos_err, pos, pos_err)
    cx.issue('sub', pos_err, goal, pos_err)
    cx.issue('sub', vel_err, speed, vel_err)
    cx.issue('sub', acc_err, accel, qacc)


def build(m=None, G=1, *, nv=None) -> _conv.Kernel:
    if m is not None:
        return m.cache((__name__, G), lambda: build(G=G, nv=m.nv))
    if type(nv) is not int or nv < 1:
        raise ValueError('expected positive integer nv')
    cx = _conv.Context(G)
    for name in BINDING.reads + BINDING.writes:
        cx.fields[name] = cx.temp(1 if name == 'timestep' else nv, nv if name == 'inertia' else 1,
                                  nl.int32 if name in _MASKS else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(inertia, qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, timestep,
               force_min, force_max, enabled, passive, feedforward, qfrc_applied):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (inertia, qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, timestep,
                  force_min, force_max, enabled, passive, feedforward, qfrc_applied)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def bind(inertia, qfrc_bias, qpos, qvel, target_qpos, target_qvel, target_qacc, kp, kd, timestep,
         force_min=-np.inf, force_max=np.inf, enabled=True, passive=False, feedforward=True, qfrc_applied=0):
    """Broadcast runtime fields only; no host-side control or dynamics."""
    inertia = np.asarray(inertia, dtype=np.float32)
    if inertia.ndim != 3 or not np.array_equal(inertia, inertia.swapaxes(1, 2)):
        raise ValueError('expected symmetric inertia batch')
    shape = inertia.shape[:2]
    timestep = np.asarray(timestep, dtype=np.float32)
    if timestep.ndim == 1:
        timestep = timestep[:, None]
    values = locals()
    fields = {'inertia': inertia, 'timestep': np.broadcast_to(timestep, (shape[0], 1))}
    for name in BINDING.reads:
        if name not in fields:
            fields[name] = np.broadcast_to(np.asarray(values[name], bool if name in _MASKS else np.float32), shape)
    if ((timestep <= 0).any() or (fields['kp'] < 0).any() or (fields['kd'] < 0).any()
            or (fields['force_min'] > fields['force_max']).any()):
        raise ValueError('expected positive timestep, nonnegative gains and ordered limits')
    return _Data(shape[0], np.float32, **fields, **{name: np.empty(shape, np.float32) for name in BINDING.writes})


def step(*args, **kwargs):
    data = bind(*args, **kwargs)
    result = build(nv=data.inertia.shape[1]).simulate(data)
    return tuple(getattr(result, name) for name in BINDING.writes)
