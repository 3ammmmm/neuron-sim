"""Runtime three-position relays and per-environment transmission loads."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding

BINDING = Binding('drive_relay',
                  ('old_mode', 'old_elapsed', 'old_act', 'ctrl', 'feedback', 'actuator_moment', 'timestep',
                   'engage', 'release', 'min_dwell', 'tau', 'gain', 'enabled', 'reset'),
                  ('mode', 'elapsed', 'act', 'actuator_force', 'qfrc_actuator'))


class RelayResult(NamedTuple):
    mode: np.ndarray
    elapsed: np.ndarray
    act: np.ndarray
    actuator_force: np.ndarray
    qfrc_actuator: np.ndarray


def _switch(cx, previous, age, enabled):
    fields = cx.fields
    ctrl = cx.select(enabled, fields['ctrl'], 0.)
    feedback = cx.select(enabled, fields['feedback'], 0.)
    error = cx.binary('sub', ctrl, feedback)
    cx.release(ctrl)
    cx.release(feedback)
    directed = cx.binary('mul', previous, error)
    hold = cx.binary('greater', directed, fields['release'])
    cx.release(directed)
    target = cx.select(hold, previous, 0.)
    cx.release(hold)
    magnitude = cx.binary('abs', error)
    below = cx.binary('greater', fields['engage'], magnitude)
    cx.release(magnitude)
    zero = cx.binary('fill', error, 0.)
    sign = cx.binary('greater', error, zero)
    negative = cx.binary('greater', zero, error)
    cx.release(error)
    cx.issue('sub', sign, sign, negative)
    cx.release(negative)
    cx.issue('copy_if', sign, target, below)
    cx.release(target)
    cx.release(below)
    locked = cx.binary('greater', fields['min_dwell'], age)
    cx.issue('copy_if', sign, previous, locked)
    cx.release(locked)
    selected = cx.select(enabled, sign, previous)
    cx.release(sign)
    cx.issue('copy', fields['mode'], selected)
    change = cx.binary('sub', selected, previous)
    clock = cx.select(change, zero, age)
    cx.release(change)
    cx.release(zero)
    cx.issue('add', clock, clock, fields['timestep'])
    cx.issue('copy', fields['elapsed'], age)
    cx.issue('copy_if', fields['elapsed'], clock, enabled)
    cx.release(clock)
    return selected


def _activate(cx, selected, start, enabled):
    fields = cx.fields
    instant = cx.binary('le', fields['tau'], 0.)
    one = cx.binary('fill', selected, 1.)
    safe = cx.select(instant, one, fields['tau'])
    ratio = emit_div(cx, fields['timestep'], safe)
    cx.release(safe)
    cx.issue('neg', ratio, ratio)
    decay = emit_exp(cx, ratio)
    cx.release(ratio)
    cx.issue('sub', decay, one, decay)
    cx.release(one)
    response = cx.binary('sub', selected, start)
    cx.issue('mul', response, response, decay)
    cx.release(decay)
    cx.issue('add', response, start, response)
    cx.issue('copy_if', response, selected, instant)
    cx.release(instant)
    cx.issue('copy', fields['act'], start)
    cx.issue('copy_if', fields['act'], response, enabled)
    cx.issue('mul', response, response, fields['gain'])
    force = fields['actuator_force']
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, response, enabled)
    cx.release(response)


def emit(cx, model, constants):
    fields = cx.fields
    previous, age, start = history = [cx.binary('copy', fields[name]) for name in BINDING.reads[:3]]
    zero = cx.binary('fill', previous, 0.)
    for tile in history:
        cx.issue('copy_if', tile, zero, fields['reset'])
    cx.release(zero)
    enabled = fields['enabled']
    selected = _switch(cx, previous, age, enabled)
    cx.release(previous)
    cx.release(age)
    _activate(cx, selected, start, enabled)
    cx.release(start)
    cx.release(selected)
    moment = fields['actuator_moment']
    clean = cx.temp(*moment.shape)
    cx.issue('fill', clean, clean, 0.)
    for dof in range(model[1]):
        cx.issue('copy_if', clean.cols(dof), moment.cols(dof), enabled)
    load = _matvec.emit_jtf(cx, clean, fields['actuator_force'])
    cx.release(clean)
    cx.issue('copy', fields['qfrc_actuator'], load)
    cx.release(load)


def build(m, G=1):
    """Specialize on (nu, nv) only; all coefficients and masks remain runtime inputs."""
    nu, nv = m
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        shape = (nu, nv) if name == 'actuator_moment' else (nv, 1) if name == 'qfrc_actuator' else (nu, 1)
        integer = name in ('old_mode', 'mode', 'enabled', 'reset')
        cx.fields[name] = cx.temp(*shape, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def frame(old_mode, old_elapsed, old_act, ctrl, feedback, actuator_moment, timestep, engage, release,
              min_dwell, tau, gain, enabled, reset):
        inputs = (old_mode, old_elapsed, old_act, ctrl, feedback, actuator_moment, timestep, engage, release,
                  min_dwell, tau, gain, enabled, reset)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _matvec.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:count], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                  for dtype in dtypes[:count]))


def run(mode, elapsed, act, ctrl, feedback, actuator_moment, timestep, engage, release, min_dwell, tau, gain,
        *, enabled=True, reset=False):
    """Pack one float32 frame, launch physical batches and discard padding."""
    nenv, nu = act.shape
    nv = actuator_moment.shape[2]
    params = (engage, release, min_dwell, tau, gain)
    if mode.dtype != np.int8 or mode.shape != act.shape or ((mode < -1) | (mode > 1)).any():
        raise ValueError('expected int8 relay modes -1, 0, 1')
    if any(field.dtype != np.float32 for field in (elapsed, act, ctrl, feedback, actuator_moment, *params)):
        raise TypeError('expected float32 relay inputs')
    if any(field.shape != act.shape for field in (elapsed, ctrl, feedback)) or actuator_moment.shape != (nenv, nu, nv):
        raise ValueError('inconsistent relay shapes')
    if any(param.shape != (nu,) or not np.isfinite(param).all() for param in params):
        raise ValueError('expected finite actuator parameters')
    dt = np.asarray(timestep, np.float32)
    invalid = (release < 0) | (engage < release) | (min_dwell < 0) | (tau < 0)
    if dt.ndim or not np.isfinite(dt) or dt < 0 or invalid.any():
        raise ValueError('invalid relay times or thresholds')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))[:, None]
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    inputs = (mode, elapsed, act, ctrl, feedback, actuator_moment,
              *(np.broadcast_to(value, act.shape) for value in (dt, *params, enabled, reset)))
    data = SimpleNamespace(nenv=nenv, **dict(zip(BINDING.reads, inputs, strict=True)))
    kernel = build((nu, nv))
    result = RelayResult(np.empty_like(mode), np.empty_like(elapsed), np.empty_like(act), np.empty_like(act),
                         np.empty((nenv, nv), np.float32))
    for batch, args in enumerate(kernel.batches(data)):
        begin = batch * 128
        for dest, src in zip(result, kernel.simulate_batch(*args), strict=True):
            rows = dest[begin:begin + 128]
            rows[:] = src.reshape(128, -1)[:len(rows)]
    return result
