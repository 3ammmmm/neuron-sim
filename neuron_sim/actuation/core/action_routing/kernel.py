"""Runtime action scaling and ordered control-slot reduction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.types import Binding, Model, Option, make_data_class

MODES = ('direct', 'velocity', 'position_delta')
BINDING = Binding('action_routing',
                  ('action', 'baseline', 'mode', 'disabled', 'reset', 'normalized', 'interval', 'ctrlrange'),
                  ('ctrl', 'clipped', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_INT = {'mode', 'disabled', 'reset', 'normalized', 'clipped', 'valid'}


def _topology(width, routes, slots):
    groups = [[] for slot in slots]
    sources = []
    for index, (source, address, _) in enumerate(routes):
        for value, limit in ((source, width), (address, len(slots))):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < limit:
                raise ValueError('invalid route index')
        sources.append(int(source))
        groups[address].append(index)
    policy = []
    for group, slot in zip(groups, slots, strict=True):
        if slot.merge not in ('single', 'sum', 'last') or (slot.merge == 'single' and len(group) > 1):
            raise ValueError('invalid merge or ambiguous control address')
        if slot.mode not in MODES or not {slot.unmapped, slot.disabled} <= {'baseline', 'zero'}:
            raise ValueError('invalid mode or fallback')
        policy.append((tuple(group[-1:] if slot.merge == 'last' else group), slot.unmapped, slot.disabled))
    return tuple(sources), tuple(policy)


def model(width, routes, slots):
    """Specialize addresses and fallback/merge rules, never frame values."""
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 0:
        raise ValueError('expected nonnegative action width')
    topology = _topology(width, routes, slots)
    return Model(Option(), {'na': width, 'nu': len(slots), 'nr': len(routes)}, {}, {'routing': topology}, np.float32)


def bind(m, action, baseline, routes, slots, ctrlrange, *, disabled=None, reset_ids=(), modes=None):
    """Pack a frame. Optional integer modes index MODES per environment and slot."""
    if action.ndim != 2 or action.dtype != np.float32 or action.shape[1] != m.na:
        raise ValueError('expected float32 action matrix matching model')
    if _topology(m.na, routes, slots) != m.stat['routing']:
        raise ValueError('routing topology changed; rebuild model')
    nenv = len(action)
    shape = (nenv, m.nu)
    if baseline.shape != shape or baseline.dtype != np.float32 or not np.isfinite(baseline).all():
        raise ValueError('expected finite float32 baseline per slot')
    bounds = np.asarray(ctrlrange, np.float32)
    if (bounds.shape != (m.nu, 2) or not (bounds[:, 0] <= bounds[:, 1]).all()
            or (bounds[:, 0] == np.inf).any() or (bounds[:, 1] == -np.inf).any()):
        raise ValueError('invalid control range')
    interval = np.zeros((max(1, m.nr), 2), np.float32)
    normalized = np.zeros(len(interval), bool)
    for index, (_, _, limits) in enumerate(routes):
        if limits is not None:
            pair = np.asarray(limits, np.float32)
            if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] > pair[1]:
                raise ValueError('invalid action interval')
            interval[index] = pair
            normalized[index] = True
    mode = np.asarray([MODES.index(slot.mode) for slot in slots], np.int32) if modes is None else np.asarray(modes)
    if (mode.shape not in ((m.nu,), shape) or mode.dtype.kind not in 'iu'
            or not ((mode >= 0) & (mode < len(MODES))).all()):
        raise ValueError('invalid control modes')
    off = np.zeros(m.nu, bool) if disabled is None else np.asarray(disabled)
    if off.dtype != np.bool_ or off.shape not in ((m.nu,), shape):
        raise ValueError('invalid disabled mask')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('expected integer reset ids')
    if (ids < 0).any() or (ids >= nenv).any():
        raise IndexError('reset outside batch')
    reset = np.zeros(nenv, bool)
    reset[ids.astype(np.int64)] = True
    if not m.na:
        action = np.zeros((nenv, 1), np.float32)
    if not m.nu:
        shape = (nenv, 1)
        baseline = np.zeros(shape, np.float32)
        mode, off, bounds = np.zeros(1, np.int32), np.zeros(1, bool), np.zeros((1, 2), np.float32)
    return _Data(nenv, np.float32, action, baseline, np.broadcast_to(mode, shape), np.broadcast_to(off, shape), reset,
                 np.broadcast_to(normalized, (nenv, len(interval))), np.broadcast_to(interval, (nenv, *interval.shape)),
                 np.broadcast_to(bounds, (*shape, 2)), np.empty_like(baseline),
                 np.empty(shape, bool), np.empty(shape, bool))


def _finite(cx, value):
    exponent = cx.binary('mask_bits', value, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    return exponent


def _clip(cx, value, lower, upper):
    below = cx.binary('greater', lower, value)
    above = cx.binary('greater', value, upper)
    cx.issue('copy_if', value, lower, below)
    cx.issue('copy_if', value, upper, above)
    cx.issue('add', below, below, above)
    cx.release(above)
    return below


def _scale(cx, sources):
    raw = gather_static(cx, cx.fields['action'], sources)
    finite = _finite(cx, raw)
    unit = cx.select(finite, raw, 0.)
    one = cx.binary('fill', unit, 1.)
    minus = cx.binary('fill', unit, -1.)
    saturated = _clip(cx, unit, minus, one)
    cx.release(minus)
    lower = cx.binary('sub', one, unit)
    upper = cx.binary('add', one, unit)
    cx.release(one)
    cx.release(unit)
    for index, weight in enumerate((lower, upper)):
        cx.issue('scale', weight, weight, .5)
        cx.issue('mul', weight, weight, cx.fields['interval'].cols(index))
    cx.issue('add', lower, lower, upper)
    cx.release(upper)
    normalized = cx.fields['normalized']
    cx.issue('copy_if', raw, lower, normalized)
    cx.release(lower)
    clipped = cx.select(normalized, saturated, 0.)
    cx.release(saturated)
    return raw, finite, clipped


def emit(cx, m):
    fields = cx.fields
    sources, policy = m.stat['routing']
    base, ctrl = fields['baseline'], fields['ctrl']
    cx.issue('copy', ctrl, base)
    target = cx.binary('fill', base, 0.)
    active = cx.binary('fill', base, 0.)
    saturated = cx.binary('fill', base, 0.)
    zero = cx.temp(1, 1)
    cx.issue('fill', zero, zero, 0.)
    if sources:
        values, finite, clipped = _scale(cx, sources)
    for address, (group, unmapped, disabled) in enumerate(policy):
        dest = ctrl.rows(address, 1)
        off = fields['disabled'].rows(address, 1)
        valid = active.rows(address, 1)
        if group:
            cx.issue('lt', valid, off, 1)
            total = target.rows(address, 1)
            hits = saturated.rows(address, 1)
            for index in group:
                cx.issue('add', total, total, values.rows(index, 1))
                cx.issue('mul', valid, valid, finite.rows(index, 1))
                cx.issue('add', hits, hits, clipped.rows(index, 1))
        elif unmapped == 'zero':
            cx.issue('copy', dest, zero)
        cx.issue('copy_if', dest, zero if disabled == 'zero' else base.rows(address, 1), off)
        cx.issue('copy_if', dest, base.rows(address, 1), fields['reset'])
        cx.issue('copy_if', valid, zero, fields['reset'])
    if sources:
        for tile in (values, finite, clipped):
            cx.release(tile)
    cx.release(zero)
    delta = cx.binary('ge', fields['mode'], MODES.index('position_delta'))
    shifted = cx.binary('add', target, base)
    cx.issue('copy_if', target, shifted, delta)
    cx.release(shifted)
    cx.release(delta)
    good = _finite(cx, target)
    cx.issue('mul', active, active, good)
    cx.release(good)
    bounds = fields['ctrlrange']
    limited = _clip(cx, target, bounds.cols(0), bounds.cols(1))
    cx.issue('add', saturated, saturated, limited)
    cx.issue('ge', saturated, saturated, 1.)
    cx.issue('mul', fields['clipped'], saturated, active)
    cx.issue('copy', fields['valid'], active)
    cx.issue('copy_if', ctrl, target, active)
    for tile in (target, active, saturated, limited):
        cx.release(tile)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(m, G):
    cx = Context(G)
    width, count, slots = max(1, m.na), max(1, m.nr), max(1, m.nu)
    rows = (width, slots, slots, slots, 1, count, count, slots, slots, slots, slots)
    for name, length in zip(BINDING.reads + BINDING.writes, rows, strict=True):
        columns = 2 if name in ('interval', 'ctrlrange') else 1
        cx.fields[name] = cx.temp(length, columns, nl.int32 if name in _INT else nl.float32)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    nreads = len(BINDING.reads)
    cx.instructions['DMA'] = len(rows)

    @nki.jit
    def kernel(action, baseline, mode, disabled, reset, normalized, interval, ctrlrange):
        buffers = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (action, baseline, mode, disabled, reset, normalized, interval, ctrlrange)
        for index in range(nreads):
            nisa.dma_copy(dst=buffers[index], src=inputs[index])
        execute_ops(buffers, ops)
        outputs = []
        for index in range(nreads, len(rows)):
            output = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=buffers[index])
            outputs.append(output)
        return tuple(outputs)

    inputs = tuple(np.int32 if name in _INT else np.float32 for name in BINDING.reads)
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:nreads], input_dtypes=inputs)


def action_routing(action, baseline, routes, slots, ctrlrange, **kwargs):
    """Simulate a single frame and return logical control, clipped and valid arrays."""
    if action.ndim != 2:
        raise ValueError('expected an action matrix')
    m = model(action.shape[1], routes, slots)
    output = build(m).simulate(bind(m, action, baseline, routes, slots, ctrlrange, **kwargs))
    return tuple(getattr(output, name)[:, :m.nu] for name in BINDING.writes)
