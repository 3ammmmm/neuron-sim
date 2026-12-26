"""Float32 OU sensor step with independent HBM drift and reading histories."""

from dataclasses import dataclass, field
from math import isfinite

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.actuation.drives.drive_parameter_drift.kernel import _response
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class

_MASKS = ('due', 'missing', 'frozen', 'reset')
BINDING = Binding('sensor_drift_process',
                  ('observation', 'drift', 'published', 'correlation_time', 'stationary_variance',
                   'elapsed', 'sample', *_MASKS), ('drift', 'published'))
_Data = make_data_class(BINDING.reads)


@dataclass(frozen=True)
class DriftSpec:
    nchannel: int
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        if type(self.nchannel) is not int or self.nchannel < 1:
            raise ValueError('expected a positive channel count')

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(observation, drift, published, correlation_time, stationary_variance, elapsed, sample,
         due, missing, frozen, reset):
    """Validate one frame and broadcast runtime ports without evaluating the dynamics."""
    observation, drift, published, sample = map(np.asarray, (observation, drift, published, sample))
    shape = observation.shape
    if observation.ndim != 2 or not shape[1] or any(
            frame.shape != shape or frame.dtype != np.float32 for frame in (observation, drift, published, sample)):
        raise ValueError('expected matching float32 sensor frames')
    nenv, channels = shape
    due, missing, frozen, reset = map(np.asarray, (due, missing, frozen, reset))
    if any(mask.shape != shape or mask.dtype != np.bool_ for mask in (due, missing, frozen)):
        raise ValueError('expected boolean channel masks')
    if reset.shape != (nenv,) or reset.dtype != np.bool_:
        raise ValueError('expected one boolean reset per environment')
    tau, variance, elapsed = (np.asarray(port, np.float32) for port in (correlation_time, stationary_variance, elapsed))
    if tau.shape != (channels,) or any(not isfinite(value) or value <= 0 for value in tau):
        raise ValueError('invalid correlation time')
    if variance.shape != (channels,) or any(not isfinite(value) or value < 0 for value in variance):
        raise ValueError('invalid stationary variance')
    if elapsed.shape not in ((), (nenv,), shape) or any(not isfinite(value) or value < 0 for value in elapsed.flat):
        raise ValueError('invalid elapsed time')
    if elapsed.ndim == 1:
        elapsed = elapsed[:, None]
    ports = (np.broadcast_to(value, shape) for value in (tau, variance, elapsed))
    return _Data(nenv, np.float32, observation, drift, published, *ports, sample, due, missing, frozen,
                 np.broadcast_to(reset[:, None], shape))


def _coefficients(cx, elapsed, tau, variance):
    """From q=exp(-dt/(4*tau)) form q^4 and (1-q)(1+q)(1+q²)(1+q⁴)."""
    rate = emit_div(cx, elapsed, tau)
    cx.issue('scale', rate, rate, -0.25)
    decay, scale = _response(cx, rate)
    cx.release(rate)
    for power in (1, 2, 4):
        factor = cx.binary('offset', decay, 1.)
        cx.issue('mul', scale, scale, factor)
        cx.release(factor)
        if power < 4:
            cx.issue('mul', decay, decay, decay)
    cx.issue('mul', scale, scale, variance)
    one = cx.binary('fill', decay, 1.)
    zero = cx.binary('le', scale, 0.)
    safe = cx.select(zero, one, scale)
    cx.release(zero)
    cx.release(one)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', scale, scale, inverse)
    cx.release(inverse)
    return decay, scale


def emit(cx, model):
    fields = cx.fields
    zero = cx.binary('fill', fields['drift'], 0.)
    drift = cx.select(fields['reset'], zero, fields['drift'])
    published = cx.select(fields['reset'], zero, fields['published'])
    variance = fields['stationary_variance']
    decay, noise = _coefficients(cx, fields['elapsed'], fields['correlation_time'], variance)
    noisy = cx.binary('greater', variance, zero)
    sample = cx.select(noisy, fields['sample'], 0.)
    cx.release(noisy)
    cx.issue('mul', noise, noise, sample)
    cx.release(sample)
    cx.issue('mul', decay, decay, drift)
    cx.issue('add', decay, decay, noise)
    cx.release(noise)
    advance = cx.binary('greater', fields['elapsed'], zero)
    cx.issue('copy_if', advance, zero, fields['frozen'])
    cx.issue('copy_if', drift, decay, advance)
    cx.release(advance)
    cx.release(decay)

    observation = fields['observation']
    finite = cx.binary('mask_bits', observation, 0x7f800000)
    cx.issue('lt', finite, finite, float('inf'))
    publish = cx.select(fields['due'], finite, 0.)
    cx.release(finite)
    for name in ('missing', 'frozen'):
        cx.issue('copy_if', publish, zero, fields[name])
    reading = cx.binary('add', observation, drift)
    cx.issue('copy_if', published, reading, publish)
    for tile in (reading, publish, zero):
        cx.release(tile)
    fields['drift'], fields['published'] = drift, published


def build(m: DriftSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    cx = _conv.Context(group)
    for name in BINDING.reads:
        cx.fields[name] = cx.temp(model.nchannel, 1, nl.int32 if name in _MASKS else nl.float32)
    emit(cx, model)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(observation, drift, published, correlation_time, stationary_variance, elapsed, sample,
               due, missing, frozen, reset):
        inputs = (observation, drift, published, correlation_time, stationary_variance, elapsed, sample,
                  due, missing, frozen, reset)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    types = tuple(np.int32 if name in _MASKS else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], input_dtypes=types)
