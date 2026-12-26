"""Runtime asymmetric slew limits for independent float32 control channels."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('drive_slew', ('previous', 'target', 'dt', 'rise', 'fall', 'lower', 'upper',
                                 'selected', 'enabled', 'reset'), ('ctrl', 'direction', 'history'))


class SlewResult(NamedTuple):
    ctrl: np.ndarray
    direction: np.ndarray
    history: np.ndarray


def emit(cx, model, constants):
    fields = cx.fields
    previous, target = fields['previous'], fields['target']
    lower, upper = fields['lower'], fields['upper']
    ctrl, history = fields['ctrl'], fields['history']

    def override(dst, value, left, right):
        condition = cx.binary('greater', left, right)
        cx.issue('copy_if', dst, value, condition)
        cx.release(condition)

    low = cx.binary('mul', fields['fall'], fields['dt'])
    high = cx.binary('mul', fields['rise'], fields['dt'])
    cx.issue('sub', low, previous, low)
    cx.issue('add', high, previous, high)
    override(low, lower, lower, low)
    override(high, upper, high, upper)
    below = cx.binary('greater', low, target)
    above = cx.binary('greater', target, high)
    cx.issue('copy', history, target)
    cx.issue('copy_if', history, low, below)
    cx.issue('copy_if', history, high, above)
    cx.release(low)
    cx.release(high)
    sign = cx.binary('sub', above, below)
    cx.release(above)
    cx.release(below)

    zero = cx.binary('fill', previous, 0.)
    neutral = cx.binary('copy', zero)
    override(neutral, lower, lower, zero)
    override(neutral, upper, zero, upper)
    cx.issue('copy_if', history, neutral, fields['reset'])
    cx.issue('copy_if', sign, zero, fields['reset'])
    cx.release(neutral)
    active = cx.temp(*previous.shape, nl.int32)
    cx.issue('fill', active, active, 0)
    cx.issue('copy_if', active, fields['enabled'], fields['selected'])
    cx.issue('copy', ctrl, previous)
    cx.issue('copy_if', ctrl, history, active)
    cx.issue('copy_if', zero, sign, active)
    cx.issue('copy', fields['direction'], zero)
    cx.issue('copy', history, ctrl)
    cx.release(active)
    cx.release(sign)
    cx.release(zero)


def build(m, G=1):
    """Specialize only the channel count and physical batch width."""
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: build(m.nu, G))
    cx = _conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        integer = name in ('selected', 'enabled', 'reset', 'direction')
        cx.fields[name] = cx.temp(1, m, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def slew(previous, target, dt, rise, fall, lower, upper, selected, enabled, reset):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, value in enumerate((previous, target, dt, rise, fall, lower, upper, selected, enabled, reset)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index, slot in enumerate(outputs):
            nisa.dma_copy(dst=result[index], src=slots[slot])
        return result[0], result[1], result[2]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        slew, shapes[:count], (np.float32,) * 7 + (np.int32,) * 3)


def run(previous, target, dt, rise, fall, lower, upper, *, selected=True, enabled=True, reset=False,
        kernel=None, launch=None):
    """Pack valid inputs and launch the same leaf for every physical batch."""
    previous, target = np.asarray(previous), np.asarray(target)
    if (previous.ndim != 2 or target.shape != previous.shape
            or previous.dtype != np.float32 or target.dtype != np.float32):
        raise ValueError('expected matching float32 control matrices')
    nenv, nu = previous.shape

    def mask(value, rows=False):
        value = np.asarray(value)
        if value.dtype != np.bool_:
            raise ValueError('expected boolean masks')
        if rows:
            value = np.broadcast_to(value, (nenv,))[:, None]
        return np.broadcast_to(value, previous.shape)

    if np.ndim(dt):
        raise ValueError('expected scalar timestep')
    data = SimpleNamespace(nenv=nenv, previous=previous, target=target, selected=mask(selected, True),
                           enabled=mask(enabled), reset=mask(reset, True))
    for name, value in zip(BINDING.reads[2:7], (dt, rise, fall, lower, upper), strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), previous.shape))
    if not nenv or not nu:
        return SlewResult(previous.copy(), np.empty(previous.shape, np.int8), previous.copy())
    if kernel is None:
        kernel = build(nu)
    if launch is None:
        launch = kernel.simulate_batch
    batches = [launch(*args) for args in kernel.batches(data)]
    ctrl, direction, history = (np.concatenate(parts).reshape(-1, nu)[:nenv] for parts in zip(*batches, strict=True))
    return SlewResult(ctrl, direction.astype(np.int8), history)
