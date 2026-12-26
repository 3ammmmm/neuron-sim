"""One observation frame with caller-owned samples and bias history."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding("observation_noise", ("observation", "bias", "noise_sample", "drift_sample", "noise_scale",
                                        "drift_scale", "retention", "bounds", "mask", "reset"),
                  ("observation", "bias"))
_Data = make_data_class(BINDING.reads)


def bind(observation, bias, noise_sample, drift_sample, noise_scale, drift_scale, retention, bounds, mask, reset):
    """Expose broadcast views for Kernel.batches; keep all parameters dynamic."""
    shape = observation.shape
    for field in (observation, bias, noise_sample, drift_sample):
        if field.ndim != 2 or field.shape != shape or field.dtype != np.float32:
            raise ValueError("expected matching float32 frames")
    nenv, channels = shape
    with np.errstate(over="ignore", invalid="ignore"):
        scales = tuple(np.asarray(value, np.float32) for value in (noise_scale, drift_scale, retention))
    if any(value.shape != (channels,) for value in scales):
        raise ValueError("expected one noise scale, drift scale and retention per channel")
    for name, value in zip(("noise_scale", "drift_scale", "retention"), scales, strict=True):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite in float32")
    bounds = np.asarray(bounds, np.float32)
    if bounds.shape != (channels, 2) or not all(lower <= upper for lower, upper in bounds):
        raise ValueError("expected ordered bounds per channel")
    mask, reset = np.asarray(mask), np.asarray(reset)
    if mask.dtype != np.bool_ or mask.shape not in ((channels,), shape):
        raise ValueError("expected a boolean channel mask")
    if reset.dtype != np.bool_ or reset.shape != (nenv,):
        raise ValueError("expected one boolean reset bit per environment")
    return _Data(nenv, np.float32, observation, bias, noise_sample, drift_sample,
                 *(np.broadcast_to(value, shape) for value in scales), np.broadcast_to(bounds.T, (nenv, 2, channels)),
                 np.broadcast_to(mask, shape), np.broadcast_to(reset[:, None], shape))


def emit(cx):
    fields = cx.fields
    history = fields["next_bias"]
    reading = fields["reading"]
    scratch = cx.temp(*history.shape)
    cx.issue("fill", scratch, scratch, 0.)
    cx.issue("copy", history, fields["bias"])
    cx.issue("copy_if", history, scratch, fields["reset"])
    cx.issue("mul", scratch, history, fields["retention"])
    cx.issue("mul", reading, fields["drift_sample"], fields["drift_scale"])
    cx.issue("add", scratch, scratch, reading)
    cx.issue("copy_if", history, scratch, fields["mask"])
    cx.issue("add", scratch, fields["observation"], history)
    cx.issue("mul", reading, fields["noise_sample"], fields["noise_scale"])
    cx.issue("add", scratch, scratch, reading)
    lower, upper = fields["bounds"].rows(0, 1), fields["bounds"].rows(1, 1)
    cx.issue("greater", reading, lower, scratch)
    cx.issue("copy_if", scratch, lower, reading)
    cx.issue("greater", reading, scratch, upper)
    cx.issue("copy_if", scratch, upper, reading)
    cx.issue("copy", reading, fields["observation"])
    cx.issue("copy_if", reading, scratch, fields["mask"])
    cx.release(scratch)


def build(nchannel, G=1) -> _conv.Kernel:
    if nchannel < 1:
        raise ValueError("a physical tile requires at least one channel")
    cx = _conv.Context(G)
    for name in BINDING.reads + ("reading", "next_bias"):
        dtype = nl.int32 if name in ("mask", "reset") else nl.float32
        cx.fields[name] = cx.temp(2 if name == "bounds" else 1, nchannel, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    cx.instructions["DMA"] = count + 2

    @nki.jit
    def kernel(observation, bias, noise_sample, drift_sample, noise_scale, drift_scale, retention, bounds, mask, reset):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (observation, bias, noise_sample, drift_sample, noise_scale, drift_scale,
                  retention, bounds, mask, reset)
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _conv.execute_ops(slots, ops)
        reading = nl.ndarray(shapes[count], nl.float32, buffer=nl.shared_hbm)
        next_bias = nl.ndarray(shapes[count + 1], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=reading, src=slots[count])
        nisa.dma_copy(dst=next_bias, src=slots[count + 1])
        return reading, next_bias

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:count], input_dtypes=(np.float32,) * 8 + (np.int32,) * 2)


def observation_noise(observation, bias, noise_sample, drift_sample, noise_scale, drift_scale, retention,
                      bounds, mask, reset):
    data = bind(observation, bias, noise_sample, drift_sample, noise_scale, drift_scale, retention, bounds, mask, reset)
    if not observation.size:
        return observation.copy(), bias.copy()
    result = build(observation.shape[1]).simulate(data)
    return result.observation, result.bias
