"""Runtime first-order drives on resident float32 tiles."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip, prim_trig
from neuron_sim.types import Binding, Model, make_data_class

BINDING = Binding('drive_lag', ('act', 'ctrl', 'timestep', 'tau_rise', 'tau_release', 'ctrlrange', 'actrange',
                                'gain', 'bias', 'enabled', 'reset'), ('act', 'actuator_force'))
_Data = make_data_class((*BINDING.reads, 'actuator_force'))


class DriveSpec(NamedTuple):
    nu: int


class DriveResult(NamedTuple):
    act: np.ndarray
    actuator_force: np.ndarray


def bind(act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias, *, enabled=True, reset=False):
    """Bind the standalone drive ports without capturing any step parameters."""
    if act.ndim != 2 or act.shape != ctrl.shape or act.dtype != np.float32 or ctrl.dtype != np.float32:
        raise ValueError('expected matching float32 (nenv, nu) states and controls')
    nenv, nu = act.shape
    for param in (tau_rise, tau_release, gain, bias):
        if param.shape != (nu,) or param.dtype != np.float32 or not np.isfinite(param).all():
            raise ValueError('expected finite float32 drive vectors')
    for limits in (ctrlrange, actrange):
        if (limits.shape != (nu, 2) or limits.dtype != np.float32 or not np.isfinite(limits).all()
                or not (limits[:, 0] <= limits[:, 1]).all()):
            raise ValueError('expected finite ordered float32 drive limits')
    dt = np.asarray(timestep, np.float32)
    if dt.ndim or not np.isfinite(dt) or dt < 0 or not (tau_rise >= 0).all() or not (tau_release >= 0).all():
        raise ValueError('expected nonnegative time constants and finite nonnegative scalar timestep')
    enabled = np.broadcast_to(enabled, act.shape)
    reset = np.broadcast_to(reset, (nenv,))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    params = (np.broadcast_to(param, (nenv, *param.shape))
              for param in (tau_rise, tau_release, ctrlrange, actrange, gain, bias))
    return _Data(nenv, np.float32, act, ctrl, np.broadcast_to(dt, act.shape), *params, enabled,
                 np.broadcast_to(reset[:, None], act.shape), np.empty_like(act))


def _clip(cx, value, limits):
    lower, upper = limits.cols(0), limits.cols(1)
    mask = cx.binary('greater', lower, value)
    cx.issue('copy_if', value, lower, mask)
    cx.issue('greater', mask, value, upper)
    cx.issue('copy_if', value, upper, mask)
    cx.release(mask)


def _fraction(cx, ratio):
    """Use exp in the tail; for x < 4 evaluate f(x/8) then f(2z) = f(z)*(2-f(z))."""
    negative = cx.binary('neg', ratio)
    decay = prim_trig.emit_exp(cx, negative)
    cx.release(negative)
    result = cx.binary('fill', ratio, 1.)
    cx.issue('sub', result, result, decay)
    cx.release(decay)
    small = cx.binary('lt', ratio, 4.)
    arg = cx.select(small, ratio, 0.)
    cx.issue('scale', arg, arg, .125)
    series = cx.binary('scale', arg, 1 / 5040)
    for coefficient in (-1 / 720, 1 / 120, -1 / 24, 1 / 6, -.5, 1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, arg)
    two = cx.binary('fill', arg, 2.)
    for _ in range(3):
        cx.issue('sub', arg, two, series)
        cx.issue('mul', series, series, arg)
    cx.release(two)
    cx.issue('copy_if', result, series, small)
    for tile in (small, arg, series):
        cx.release(tile)
    return result


def emit(cx, model):
    fields = cx.fields
    start = fields['act']
    zero = cx.binary('fill', start, 0.)
    cx.issue('copy_if', start, zero, fields['reset'])
    cx.release(zero)
    _clip(cx, start, fields['actrange'])
    target = cx.select(fields['enabled'], fields['ctrl'], 0.)
    _clip(cx, target, fields['ctrlrange'])
    rising = cx.binary('greater', target, start)
    tau = cx.select(rising, fields['tau_rise'], fields['tau_release'])
    cx.release(rising)
    direct = cx.binary('le', tau, 0.)
    unit = cx.binary('fill', tau, 1.)
    cx.issue('copy_if', tau, unit, direct)
    cx.release(unit)
    ratio = prim_recip.emit_div(cx, fields['timestep'], tau)
    cx.release(tau)
    fraction = _fraction(cx, ratio)
    cx.release(ratio)
    updated = cx.select(direct, start, target)
    cx.issue('sub', updated, updated, start)
    cx.issue('mul', updated, updated, fraction)
    cx.release(fraction)
    cx.issue('add', updated, start, updated)
    cx.issue('copy_if', updated, target, direct)
    cx.release(direct)
    cx.release(target)
    _clip(cx, updated, fields['actrange'])
    cx.issue('copy_if', start, updated, fields['enabled'])
    cx.issue('mul', updated, start, fields['gain'])
    cx.issue('add', updated, updated, fields['bias'])
    force = fields['actuator_force']
    cx.issue('fill', force, force, 0.)
    cx.issue('copy_if', force, updated, fields['enabled'])
    cx.release(updated)


def build(m: Model | DriveSpec, G=1) -> _conv.Kernel:
    if isinstance(m, Model):
        return m.cache((__name__, G), lambda: build(DriveSpec(m.nu), G))
    if m.nu < 1:
        raise ValueError('physical tiles require at least one drive')
    cx = _conv.Context(G)
    for name in (*BINDING.reads, 'actuator_force'):
        dtype = nl.int32 if name in ('enabled', 'reset') else nl.float32
        cx.fields[name] = cx.temp(m.nu, 2 if name in ('ctrlrange', 'actrange') else 1, dtype)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + 2

    @nki.jit
    def kernel(act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias, enabled, reset):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias, enabled, reset)
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        state = nl.ndarray(shapes[0], nl.float32, buffer=nl.shared_hbm)
        force = nl.ndarray(shapes[count], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=state, src=slots[0])
        nisa.dma_copy(dst=force, src=slots[count])
        return state, force

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], (np.float32,) * (count - 2) + (np.int32, np.int32))


def run(act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias, *, enabled=True, reset=False):
    data = bind(act, ctrl, timestep, tau_rise, tau_release, ctrlrange, actrange, gain, bias,
                enabled=enabled, reset=reset)
    if act.size:
        data = build(DriveSpec(act.shape[1])).simulate(data)
    return DriveResult(data.act, data.actuator_force)
