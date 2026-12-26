"""One float32 drift step. The bias output is the next launch's history input."""

from dataclasses import dataclass, field
from math import isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class

_MASKS = ('enabled', 'frozen', 'reset', 'restore')
BINDING = Binding('parameter_drift', ('bias', 'innovation', 'dt', 'baseline', 'tau', 'sigma', 'lower', 'upper',
                                      *_MASKS), ('bias', 'value', 'active', 'clipped'))
_Data = make_data_class(BINDING.reads + BINDING.writes[1:])


@dataclass(frozen=True)
class DriftSpec:
    """Only column counts and routing are static; coefficients are runtime ports."""

    nparam: int
    ninnovation: int
    group: tuple[int, ...] | None = None
    _kernels: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self):
        if self.nparam < 1 or self.ninnovation < 1:
            raise ValueError('expected positive drift dimensions')
        if self.group is None and self.nparam != self.ninnovation:
            raise ValueError('expected one innovation per parameter without group')
        indices = np.arange(self.nparam) if self.group is None else np.asarray(self.group)
        if (indices.shape != (self.nparam,) or indices.dtype.kind not in 'iu'
                or any(not 0 <= int(index) < self.ninnovation for index in indices)):
            raise ValueError('invalid innovation column indices')
        object.__setattr__(self, 'group', tuple(map(int, indices)))

    def cache(self, key, factory):
        if key not in self._kernels:
            self._kernels[key] = factory()
        return self._kernels[key]


def bind(baseline, bias, innovation, dt, tau, sigma, bounds, *, enabled=True, frozen=False, reset=False, restore=False):
    """Broadcast input views only. Group selection and all dynamics run in SBUF."""
    if bias.dtype != np.float32 or innovation.dtype != np.float32:
        raise TypeError('drift requires float32 bias and innovations')
    nenv, nparam = bias.shape
    if innovation.ndim != 2 or innovation.shape[0] != nenv:
        raise ValueError('expected an innovation matrix with matching batch size')
    baseline, tau, sigma, bounds, dt = (np.asarray(item, np.float32) for item in (baseline, tau, sigma, bounds, dt))
    if any(item.shape != (nparam,) for item in (baseline, tau, sigma)) or bounds.shape != (nparam, 2):
        raise ValueError('invalid parameter shapes')
    for base, (lower, upper), time, deviation in zip(baseline, bounds, tau, sigma, strict=True):
        if not isfinite(base) or not lower <= base <= upper:
            raise ValueError('expected finite baseline within bounds')
        if not isfinite(time) or time <= 0 or not isfinite(deviation) or deviation < 0:
            raise ValueError('invalid time constant or deviation')
    if dt.shape not in ((), (nenv,)) or any(not isfinite(step) or step < 0 for step in dt.flat):
        raise ValueError('invalid time step')

    def mask(value, per_parameter=False):
        value = np.asarray(value)
        if value.dtype != np.bool_:
            raise TypeError('expected boolean mask')
        if per_parameter and value.shape == bias.shape:
            return value
        if value.shape not in ((), (nenv,)):
            raise ValueError('invalid mask shape')
        return np.broadcast_to(value.reshape(-1, 1), bias.shape)

    views = (np.broadcast_to(item, bias.shape) for item in (dt.reshape(-1, 1), baseline, tau, sigma, *bounds.T))
    return _Data(nenv, np.float32, bias, innovation, *views, mask(enabled, True), mask(frozen, True),
                 mask(reset), mask(restore), np.empty_like(bias), np.empty_like(bias, bool), np.empty_like(bias, bool))


def _noise_factor(cx, negative_rate):
    """sqrt(-expm1(-2r)); use a sixth-order series near zero to avoid cancellation."""
    argument = cx.binary('scale', negative_rate, 2.)
    exponential = emit_exp(cx, argument)
    variance = cx.binary('fill', argument, 1.)
    cx.issue('sub', variance, variance, exponential)
    cx.release(exponential)
    small = cx.binary('ge', argument, -0.125)
    local = cx.select(small, argument, 0.)
    cx.release(argument)
    series = cx.binary('scale', local, -1 / 720)
    for coefficient in (-1 / 120, -1 / 24, -1 / 6, -0.5, -1.):
        cx.issue('offset', series, series, coefficient)
        cx.issue('mul', series, series, local)
    cx.release(local)
    cx.issue('copy_if', variance, series, small)
    cx.release(series)
    cx.release(small)
    zero = cx.binary('le', variance, 0.)
    one = cx.binary('fill', variance, 1.)
    safe = cx.select(zero, one, variance)
    cx.release(one)
    cx.release(zero)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', variance, variance, inverse)
    cx.release(inverse)
    return variance


def emit(cx, model):
    """Update resident history; active means advanced, clipped means visibly saturated."""
    fields = cx.fields
    bias = fields['bias']
    zero = cx.binary('fill', bias, 0.)
    history = cx.select(fields['reset'], zero, bias)
    cx.issue('copy_if', history, zero, fields['restore'])
    positive = cx.binary('greater', fields['dt'], zero)
    active = cx.select(fields['enabled'], positive, 0.)
    cx.release(positive)
    for name in ('frozen', 'restore'):
        cx.issue('copy_if', active, zero, fields[name])
    cx.issue('copy', fields['active'], active)

    rate = emit_div(cx, fields['dt'], fields['tau'])
    cx.issue('neg', rate, rate)
    decay = emit_exp(cx, rate)
    factor = _noise_factor(cx, rate)
    cx.release(rate)
    routed = _conv.gather_static(cx, fields['innovation'], model.group)
    silent = cx.binary('le', fields['sigma'], 0.)
    cx.issue('copy_if', routed, zero, silent)
    cx.release(silent)
    cx.issue('mul', factor, factor, fields['sigma'])
    cx.issue('mul', factor, factor, routed)
    cx.release(routed)
    cx.issue('mul', decay, decay, history)
    cx.issue('add', decay, decay, factor)
    cx.release(factor)
    cx.issue('copy_if', history, decay, active)
    cx.release(active)
    cx.release(decay)
    fields['bias'] = history

    value = fields['value']
    cx.issue('copy', value, fields['baseline'])
    total = cx.binary('add', value, history)
    cx.issue('copy_if', value, total, fields['enabled'])
    cx.issue('copy_if', value, fields['baseline'], fields['restore'])
    cx.release(total)
    low = cx.binary('greater', fields['lower'], value)
    high = cx.binary('greater', value, fields['upper'])
    cx.issue('copy_if', value, fields['lower'], low)
    cx.issue('copy_if', value, fields['upper'], high)
    cx.issue('add', low, low, high)
    cx.issue('copy', fields['clipped'], low)
    for tile in (zero, low, high):
        cx.release(tile)


def build(m: DriftSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group_width):
    cx = _conv.Context(group_width)
    for name in BINDING.reads + BINDING.writes[1:]:
        rows = model.ninnovation if name == 'innovation' else model.nparam
        dtype = nl.int32 if name in (*_MASKS, 'active', 'clipped') else nl.float32
        cx.fields[name] = cx.temp(rows, 1, dtype)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(bias, innovation, dt, baseline, tau, sigma, lower, upper, enabled, frozen, reset, restore):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (bias, innovation, dt, baseline, tau, sigma, lower, upper, enabled, frozen, reset, restore)
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group_width, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
