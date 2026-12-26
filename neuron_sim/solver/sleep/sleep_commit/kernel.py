"""Standalone maximal-coordinate sleep commit, with the pre-solve seed as a side output."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime import conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding


class SleepState(NamedTuple):
    xpos: np.ndarray
    xquat: np.ndarray
    qvel: np.ndarray
    qacc_warmstart: np.ndarray
    sleeping: np.ndarray


BINDING = Binding('sleep_commit', SleepState._fields + ('qacc', 'xfrc_applied', 'inv_mass', 'inv_inertia',
                                                       'dt', 'wake', 'active', 'fixed', 'flags'),
                  SleepState._fields + ('solver_seed',))


def _copy_if(cx, dst, src, mask):
    for col in range(dst.shape[1]):
        cx.issue('copy_if', dst.cols(col), src.cols(col), mask)


def _masked(cx, src, mask):
    result = cx.binary('fill', src, 0.)
    _copy_if(cx, result, src, mask)
    return result


def emit(cx, model, constants):
    fields = cx.fields
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('mask_bits', bad, fields['flags'], 1 << bit('BAD_STATE'))
    dynamic, moving, asleep, continuing = (cx.temp(model, 1, nl.int32) for _ in range(4))
    cx.issue('fill', dynamic, dynamic, 1)
    cx.issue('mul_rows', moving, dynamic, bad)
    cx.issue('sub', dynamic, dynamic, moving)
    zero = cx.temp(model, 1, nl.int32)
    cx.issue('fill', zero, zero, 0)
    cx.issue('copy_if', dynamic, zero, fields['fixed'])
    cx.issue('mul', moving, dynamic, fields['active'])
    cx.issue('copy_if', moving, dynamic, fields['wake'])
    cx.issue('copy', asleep, fields['sleeping'])
    cx.issue('copy_if', asleep, dynamic, dynamic)
    cx.issue('copy_if', asleep, zero, moving)
    cx.issue('copy', continuing, moving)
    for mask in ('sleeping', 'wake'):
        cx.issue('copy_if', continuing, zero, fields[mask])
    fields['solver_seed'] = _masked(cx, fields['qacc_warmstart'], continuing)
    cx.issue('copy', continuing, moving)
    cx.issue('copy_if', continuing, zero, fields['sleeping'])
    fields['sleeping'] = asleep
    cx.release(bad)
    cx.release(zero)

    wrench = _masked(cx, fields['xfrc_applied'], moving)
    mass = _masked(cx, fields['inv_mass'], moving)
    inertia = _masked(cx, fields['inv_inertia'], moving)
    acceleration = _masked(cx, fields['qacc'], moving)
    linear = _math.emit_scale_add(cx, acceleration.cols(0, 3), mass, wrench.cols(0, 3))
    angular = _math.emit_mat_vec(cx, inertia, wrench.cols(3, 3))
    cx.issue('copy', acceleration.cols(0, 3), linear)
    cx.issue('add', acceleration.cols(3, 3), acceleration.cols(3, 3), angular)
    for tile in (wrench, mass, inertia, linear, angular):
        cx.release(tile)

    base = _masked(cx, fields['qvel'], continuing)
    velocity = _math.emit_scale_add(cx, base, fields['dt'], acceleration)
    cx.release(base)
    cx.release(continuing)
    origin = _masked(cx, fields['xpos'], moving)
    position = _math.emit_scale_add(cx, origin, fields['dt'], velocity.cols(0, 3))
    cx.release(origin)
    quat = _masked(cx, fields['xquat'], moving)
    inverse = _math.emit_quat_inv(cx, quat)
    local = _math.emit_rotate(cx, velocity.cols(3, 3), inverse)
    cx.release(inverse)
    orientation = _math.emit_quat_integrate(cx, quat, local, fields['dt'])
    for tile in (local, quat):
        cx.release(tile)
    for name, value, mask in (('xpos', position, moving), ('xquat', orientation, moving),
                              ('qvel', velocity, dynamic), ('qacc_warmstart', acceleration, dynamic)):
        result = cx.binary('copy', fields[name])
        _copy_if(cx, result, value, mask)
        fields[name] = result
        cx.release(value)
    cx.release(dynamic)
    cx.release(moving)


def build(m, G=1):
    """The standalone model is the number of bodies per environment."""
    bodies = getattr(m, 'nbody', m)
    cx = conv.Context(G)
    widths = (3, 4, 6, 6, 1, 6, 6, 1, 9, 1, 1, 1, 1, 1)
    types = []
    for name, width in zip(BINDING.reads, widths, strict=True):
        integer = name in ('sleeping', 'wake', 'active', 'fixed', 'flags')
        types.append(np.int32 if integer else np.float32)
        cx.fields[name] = cx.temp(1 if name == 'flags' else bodies, width, nl.int32 if integer else nl.float32)
    emit(cx, bodies, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(types) + len(outputs)

    @nki.jit
    def commit(xpos, xquat, qvel, qacc_warmstart, sleeping, qacc, xfrc_applied, inv_mass, inv_inertia,
               dt, wake, active, fixed, flags):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, qvel, qacc_warmstart, sleeping, qacc, xfrc_applied, inv_mass, inv_inertia,
                  dt, wake, active, fixed, flags)
        for index, src in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=src)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       commit, shapes[:len(types)], tuple(types))


def launch(kernel, execute, state, qacc, xfrc_applied, inv_mass, inv_inertia, dt, *, wake, active, fixed, flags):
    """Pack one frame, returning only device-produced state and seed."""
    shape = state.sleeping.shape
    if len(shape) != 2 or any(mask.shape != shape or mask.dtype != np.bool_
                              for mask in (state.sleeping, wake, active, fixed)):
        raise ValueError('expected boolean body masks')
    if flags.shape != shape[:1] or flags.dtype.kind not in 'iu':
        raise ValueError('expected integer environment flags')
    arrays = (*state[:4], qacc, xfrc_applied, inv_mass, inv_inertia)
    tails = ((3,), (4,), (6,), (6,), (6,), (6,), (), (3, 3))
    if any(array.dtype != np.float32 or array.shape != shape + tail
           for array, tail in zip(arrays, tails, strict=True)):
        raise ValueError('expected matching float32 body arrays')
    dt = np.asarray(dt, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt <= 0:
        raise ValueError('expected positive finite scalar dt')
    data = SimpleNamespace(nenv=shape[0], **state._asdict(), qacc=qacc, xfrc_applied=xfrc_applied,
                           inv_mass=inv_mass, inv_inertia=inv_inertia, dt=np.broadcast_to(dt, shape),
                           wake=wake, active=active, fixed=fixed, flags=flags)
    batches = [execute(*args) for args in kernel.batches(data)]
    if not batches:
        return SleepState(*(array.copy() for array in state)), state.qacc_warmstart.copy()
    values = [np.concatenate(parts).reshape(-1, *src.shape[1:])[:data.nenv]
              for parts, src in zip(zip(*batches, strict=True), (*state, state.qacc_warmstart), strict=True)]
    return SleepState(*values[:4], values[4].astype(bool)), values[5]


def run(state, *args, **kwargs):
    kernel = build(state.sleeping.shape[1])
    return launch(kernel, kernel.simulate_batch, state, *args, **kwargs)[0]
