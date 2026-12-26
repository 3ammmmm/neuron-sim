"""One runtime frame of independent scalar random-walk filters."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.types import Binding

BINDING = Binding('scalar_observation_fusion',
                  ('observation', 'dt', 'process_variance', 'bias', 'measurement_variance', 'valid',
                   'old_estimate', 'old_variance', 'old_initialized', 'active', 'reset'),
                  ('estimate', 'variance', 'initialized', 'weights', 'contribution', 'count'))


class FusionState(NamedTuple):
    estimate: np.ndarray
    variance: np.ndarray
    initialized: np.ndarray


class FusionResult(NamedTuple):
    state: FusionState
    weights: np.ndarray
    contribution: np.ndarray
    count: np.ndarray


def _expand(cx, channel, width):
    result = cx.temp(channel.shape[0], width)
    for index in range(width):
        cx.issue('copy', result.cols(index), channel)
    return result


def _vector(cx, value):
    return cx.binary('recip_exact', value)


def emit(cx, model, constants):
    channels, sources = model
    fields = cx.fields
    keep = cx.binary('lt', fields['reset'], 1.)
    known = cx.binary('mul_rows', fields['old_initialized'], keep)
    cx.release(keep)
    previous = cx.select(known, fields['old_estimate'], 0.)
    predicted = cx.select(known, fields['old_variance'], 0.)
    advancing = cx.binary('mul_rows', known, fields['active'])
    increment = cx.binary('mul', fields['dt'], fields['process_variance'])
    cx.issue('add', increment, predicted, increment)
    cx.issue('copy_if', predicted, increment, advancing)
    cx.release(increment)
    cx.release(advancing)

    obs = fields['observation']
    used = cx.binary('mask_bits', obs, 0x7f800000)
    cx.issue('lt', used, used, float('inf'))
    cx.issue('mul', used, used, fields['valid'])
    active = _expand(cx, fields['active'], sources)
    cx.issue('mul_rows', used, used, active)
    cx.release(active)
    count = cx.temp(channels, 1)
    cx.issue('sum_cols', count, used)
    cx.issue('copy', fields['count'], count)
    update = cx.binary('ge', count, 1.)
    cx.release(count)
    allowed = cx.binary('le', predicted, 0.)
    cx.issue('mul', allowed, allowed, known)
    cx.issue('lt', allowed, allowed, 1.)
    cx.issue('mul', update, update, allowed)
    cx.release(allowed)

    noise = fields['measurement_variance']
    candidates = cx.select(used, noise, float('inf'))
    minimum = cx.temp(channels, 1)
    cx.issue('min_cols', minimum, candidates)
    cx.release(candidates)
    smaller = cx.binary('greater', minimum, predicted)
    cx.issue('mul', smaller, smaller, known)
    cx.issue('copy_if', minimum, predicted, smaller)
    cx.release(smaller)
    scale = cx.select(update, minimum, 0.)
    cx.release(minimum)
    has_prior = cx.binary('mul', known, update)
    denominator = cx.select(has_prior, predicted, 1.)
    numerator = cx.select(has_prior, scale, 0.)
    cx.release(has_prior)
    prior = emit_div(cx, numerator, denominator, seed=_vector, steps=0)
    cx.release(numerator)
    cx.release(denominator)
    expanded = _expand(cx, scale, sources)
    cx.issue('mul', expanded, expanded, used)
    source = emit_div(cx, expanded, noise, seed=_vector, steps=0)
    cx.release(expanded)
    total = cx.temp(channels, 1)
    cx.issue('sum_cols', total, source)
    cx.issue('add', total, total, prior)
    safe = cx.select(update, total, 1.)
    cx.release(total)
    inverse = emit_recip(cx, safe, seed=_vector, steps=0)
    cx.release(safe)
    normalizer = _expand(cx, inverse, sources)
    cx.issue('mul', fields['weights'], source, normalizer)
    cx.release(source)
    cx.release(normalizer)
    clean = cx.select(used, obs, fields['bias'])
    cx.release(used)
    cx.issue('sub', clean, clean, fields['bias'])
    cx.issue('mul', fields['contribution'], clean, fields['weights'])
    cx.release(clean)

    summed = cx.temp(channels, 1)
    cx.issue('sum_cols', summed, fields['contribution'])
    cx.issue('mul', prior, prior, inverse)
    cx.issue('mul', prior, prior, previous)
    cx.issue('add', summed, summed, prior)
    cx.issue('mul', scale, scale, inverse)
    cx.issue('copy_if', previous, summed, update)
    cx.issue('copy_if', predicted, scale, update)
    cx.issue('copy_if', known, update, update)
    for name, tile in zip(BINDING.writes[:3], (previous, predicted, known), strict=True):
        cx.issue('copy', fields[name], tile)
    for tile in (summed, prior, inverse, scale, update, previous, predicted, known):
        cx.release(tile)


def build(m, G=1):
    """Specialize on (channels, physical sources); all history is runtime data."""
    channels, sources = m
    cx = conv.Context(G)
    for name in (*BINDING.reads, *BINDING.writes):
        rows = 1 if name in ('active', 'reset') else channels
        width = sources if name in ('observation', 'bias', 'measurement_variance', 'valid',
                                    'weights', 'contribution') else 1
        integer = name in ('valid', 'active', 'reset', 'old_initialized', 'initialized', 'count')
        cx.fields[name] = cx.temp(rows, width, nl.int32 if integer else nl.float32)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def frame(observation, dt, process_variance, bias, measurement_variance, valid,
              old_estimate, old_variance, old_initialized, active, reset):
        args = (observation, dt, process_variance, bias, measurement_variance, valid,
                old_estimate, old_variance, old_initialized, active, reset)
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        conv.execute_ops(slots, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[index])
            result.append(dest)
        return tuple(result)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       frame, shapes[:inputs], tuple(np.int32 if dtype == nl.int32 else np.float32
                                                  for dtype in dtypes[:inputs]))


def _mask(value, shape, default):
    result = np.full(shape, default) if value is None else np.asarray(value)
    if result.dtype != np.bool_ or result.shape != shape:
        raise ValueError(f'expected boolean mask of shape {shape}')
    return result


def _parameter(value, shape):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf':
        raise ValueError('expected real parameter')
    array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all():
        raise ValueError('expected finite parameter')
    return np.broadcast_to(array, shape)


def scalar_observation_fusion(observation, dt, process_variance, bias, measurement_variance, *,
                              valid=None, state=None, active=None, reset=None, launch=None):
    """Pack a float32 frame; feed the returned state into the next launch."""
    observation = np.asarray(observation)
    if observation.ndim != 3 or observation.dtype != np.float32:
        raise ValueError('expected float32 observation[E,C,S]')
    nenv, channels, sources = observation.shape
    grid = (nenv, channels)
    active = _mask(active, (nenv,), True)
    reset = _mask(reset, (nenv,), False)
    valid = _mask(valid, observation.shape, True)
    dt = _parameter(dt, grid)
    rate = _parameter(process_variance, grid)
    bias = _parameter(bias, observation.shape)
    noise = _parameter(measurement_variance, observation.shape)
    if (dt < 0).any() or (rate < 0).any() or (noise <= 0).any():
        raise ValueError('expected nonnegative dt and rate, positive measurement variance')
    if state is None:
        state = FusionState(np.zeros(grid, np.float32), np.zeros(grid, np.float32), np.zeros(grid, bool))
    if not all(isinstance(field, np.ndarray) and field.shape == grid and field.dtype == dtype
               for field, dtype in zip(state, (np.float32, np.float32, bool), strict=True)):
        raise ValueError('incompatible fusion state')
    if not np.isfinite(state[0]).all() or not np.isfinite(state[1]).all() or (state[1] < 0).any():
        raise ValueError('invalid fusion state')
    if not nenv or not channels:
        return FusionResult(FusionState(*(field.copy() for field in state)), observation.copy(),
                            observation.copy(), np.empty(grid, int))
    if not sources:
        observation = np.zeros((*grid, 1), np.float32)
        valid = np.zeros_like(observation, bool)
        bias = observation
        noise = np.ones_like(observation)
    kernel = build((channels, max(1, sources)))
    data = SimpleNamespace(nenv=nenv, observation=observation, dt=dt, process_variance=rate, bias=bias,
                           measurement_variance=noise, valid=valid, old_estimate=state[0], old_variance=state[1],
                           old_initialized=state[2], active=active, reset=reset)
    batches = [kernel.simulate_batch(*args) if launch is None else launch(kernel, *args)
               for args in kernel.batches(data)]
    estimate, variance, initialized, weights, contribution, count = (
        np.concatenate(parts).reshape(-1, channels, parts[0].shape[-1])[:nenv]
        for parts in zip(*batches, strict=True))
    posterior = FusionState(estimate[..., 0], variance[..., 0], initialized[..., 0].astype(bool))
    return FusionResult(posterior, weights[..., :sources], contribution[..., :sources], count[..., 0].astype(int))
