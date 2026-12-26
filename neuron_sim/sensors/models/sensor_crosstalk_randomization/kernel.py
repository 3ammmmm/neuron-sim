"""Original NKI implementation of single-frame sensor crosstalk."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, Model, Option, make_data_class

BINDING = Binding('sensor_crosstalk_randomization',
                  ('observation', 'limits', 'samples', 'bounds', 'valid', 'enabled', 'state', 'resample'),
                  ('reading', 'saturated', 'good', 'matrix', 'gains'))
_Data = make_data_class(BINDING.reads + BINDING.writes)


def bind(observation, groups, limits, samples, bounds, *, valid=None, enabled=None, state=None, resample=None):
    """Specialize the group index table only; all masks and intervals remain inputs."""
    if observation.ndim != 2 or observation.dtype != np.float32:
        raise ValueError('expected float32 observation (E,C)')
    nenv, channels = observation.shape
    if samples.ndim != 2 or len(samples) != nenv or samples.dtype != np.float32:
        raise ValueError('expected float32 samples (E,G)')
    count = samples.shape[1]
    for interval, size in ((limits, count), (bounds, channels)):
        if (interval.shape != (size, 2) or interval.dtype != np.float32 or not np.isfinite(interval).all()
                or (interval[:, 0] > interval[:, 1]).any()):
            raise ValueError('expected finite ordered float32 intervals')
    groups = np.asarray(groups)
    if (groups.shape != (channels, channels) or groups.dtype.kind != 'i' or (groups < -1).any()
            or (groups >= count).any() or (groups.diagonal() != -1).any()):
        raise ValueError('invalid group table')
    matrix_shape = (nenv, channels, channels)
    if enabled is None:
        enabled = np.ones(groups.shape, bool)
    if enabled.dtype != bool or enabled.shape not in (groups.shape, matrix_shape):
        raise ValueError('invalid enabled mask')
    if valid is None:
        valid = np.ones(observation.shape, bool)
    if valid.dtype != bool or valid.shape != observation.shape:
        raise ValueError('invalid valid mask')
    if resample is None:
        resample = np.ones(samples.shape, bool)
    if resample.dtype != bool or resample.shape != samples.shape:
        raise ValueError('invalid resample mask')
    if state is None:
        if not resample.all():
            raise ValueError('retained groups require state')
        state = samples
    if state.shape != samples.shape or state.dtype != np.float32:
        raise ValueError('invalid state')
    selected = samples[resample]
    if not ((selected >= 0) & (selected <= 1)).all():
        raise ValueError('selected samples must be in [0,1]')
    if not (resample | ((state >= limits[:, 0]) & (state <= limits[:, 1]))).all():
        raise ValueError('retained state outside limits')
    model = Model(Option(), dict(nchannel=channels, ngroup=count), dict(groups=groups), {}, np.float32)
    outputs = (np.empty_like(observation), np.empty_like(valid), np.empty_like(valid),
               np.empty(matrix_shape, np.float32), np.empty_like(samples))
    if not channels:
        observation = np.zeros((nenv, 1), np.float32)
        valid = np.ones_like(observation, bool)
        bounds = np.zeros((1, 2), np.float32)
        enabled = np.zeros((1, 1), bool)
        matrix_shape = (nenv, 1, 1)
    if not count:
        samples = state = np.zeros((nenv, 1), np.float32)
        limits = np.zeros((1, 2), np.float32)
        resample = np.ones_like(samples, bool)
    data = _Data(nenv, np.float32, observation, np.broadcast_to(limits, (nenv, *limits.shape)), samples,
                 np.broadcast_to(bounds, (nenv, *bounds.shape)), valid, np.broadcast_to(enabled, matrix_shape),
                 state, resample, *outputs)
    return model, data


def sensor_crosstalk_randomization(observation, groups, limits, samples, bounds, **kwargs):
    model, data = bind(observation, groups, limits, samples, bounds, **kwargs)
    result, _ = _conv.run_segment(model, data, BINDING.segment)
    return tuple(getattr(result, name) for name in BINDING.writes)


def _clip(cx, value, interval):
    low, high = interval.cols(0), interval.cols(1)
    below = cx.binary('greater', low, value)
    above = cx.binary('greater', value, high)
    cx.issue('copy_if', value, low, below)
    cx.issue('copy_if', value, high, above)
    cx.issue('add', below, below, above)
    cx.release(above)
    return below


def _sample(cx):
    fields = cx.fields
    limits, mask = fields['limits'], fields['resample']
    unit = cx.select(mask, fields['samples'], 0.)
    draw = cx.binary('fill', unit, 1.)
    cx.issue('sub', draw, draw, unit)
    cx.issue('mul', draw, draw, limits.cols(0))
    cx.issue('mul', unit, unit, limits.cols(1))
    cx.issue('add', draw, draw, unit)
    cx.release(unit)
    cx.release(_clip(cx, draw, limits))
    fields['gains'] = cx.select(mask, draw, fields['state'])
    cx.release(draw)


def _finite(cx, value):
    magnitude = cx.binary('mask_bits', value, 0x7fffffff)
    finite = cx.binary('lt', magnitude, float('inf'))
    cx.release(magnitude)
    return finite


def _mix(cx, matrix, clean, start, count):
    """Match the float32 contiguous sum's eight lanes and block split."""
    if count > 128:
        split = count // 16 * 8
        left = _mix(cx, matrix, clean, start, split)
        right = _mix(cx, matrix, clean, start + split, count - split)
        cx.issue('add', left, left, right)
        cx.release(right)
        return left
    lanes = 8 if count >= 8 else 1
    accumulators = []
    aligned = count - count % lanes
    for offset in range(aligned):
        source = start + offset
        term = cx.binary('mul_rows', matrix.cols(source), clean.rows(source, 1))
        if offset < lanes:
            accumulators.append(term)
        else:
            lane = accumulators[offset % lanes]
            cx.issue('add', lane, lane, term)
            cx.release(term)
    while len(accumulators) > 1:
        for left, right in zip(accumulators[::2], accumulators[1::2], strict=True):
            cx.issue('add', left, left, right)
            cx.release(right)
        accumulators = accumulators[::2]
    total = accumulators[0]
    for source in range(start + aligned, start + count):
        term = cx.binary('mul_rows', matrix.cols(source), clean.rows(source, 1))
        cx.issue('add', total, total, term)
        cx.release(term)
    return total


def emit(cx, model):
    fields = cx.fields
    if model.ngroup:
        _sample(cx)
    if not model.nchannel:
        return
    matrix = cx.binary('fill', fields['enabled'], 0.)
    for dest, row in enumerate(model.groups):
        for source, group in enumerate(row):
            cell = matrix.rows(dest, 1).cols(source)
            if dest == source:
                cx.issue('fill', cell, cell, 1.)
            elif group >= 0:
                enabled = fields['enabled'].rows(dest, 1).cols(source)
                cx.issue('copy_if', cell, fields['gains'].rows(int(group), 1), enabled)
    fields['matrix'] = matrix
    available = _finite(cx, fields['observation'])
    cx.issue('mul', available, available, fields['valid'])
    clean = cx.select(available, fields['observation'], 0.)
    mixed = _mix(cx, matrix, clean, 0, model.nchannel)
    cx.release(clean)
    missing = cx.binary('lt', available, 1.)
    cx.release(available)
    connected = cx.binary('mask_bits', matrix, 0x7fffffff)
    cx.issue('le', connected, connected, 0.)
    cx.issue('lt', connected, connected, 1.)
    for source in range(model.nchannel):
        column = connected.cols(source)
        cx.issue('mul_rows', column, column, missing.rows(source, 1))
    cx.release(missing)
    good = cx.temp(model.nchannel, 1)
    cx.issue('sum_cols', good, connected)
    cx.release(connected)
    cx.issue('lt', good, good, 1.)
    finite = _finite(cx, mixed)
    cx.issue('mul', good, good, finite)
    cx.release(finite)
    saturated = _clip(cx, mixed, fields['bounds'])
    fields['reading'] = cx.select(good, mixed, 0.)
    cx.release(mixed)
    cx.issue('mul', saturated, saturated, good)
    for name, mask in (('saturated', saturated), ('good', good)):
        fields[name] = cx.temp(model.nchannel, 1, nl.int32)
        cx.issue('copy', fields[name], mask)
        cx.release(mask)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, width):
    cx = _conv.Context(width)
    channels, count = max(1, model.nchannel), max(1, model.ngroup)
    shapes = ((channels, 1), (count, 2), (count, 1), (channels, 2), (channels, 1), (channels, channels),
              (count, 1), (count, 1))
    types = tuple(np.int32 if name in ('valid', 'enabled', 'resample') else np.float32 for name in BINDING.reads)
    for name, shape, dtype in zip(BINDING.reads, shapes, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    emit(cx, model)
    names = tuple(name for name in BINDING.writes if name in cx.fields) or ('observation',)
    targets = tuple(cx.fields[name].slot for name in names)
    slots, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(shapes) + len(names)

    @nki.jit
    def kernel(observation, limits, samples, bounds, valid, enabled, state, resample):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(slots)]
        for index, arg in enumerate((observation, limits, samples, bounds, valid, enabled, state, resample)):
            nisa.dma_copy(dst=tiles[index], src=arg)
        _conv.execute_ops(tiles, ops)
        outputs = []
        for slot in targets:
            output = nl.ndarray(slots[slot], dtypes[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            outputs.append(output)
        return tuple(outputs)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, width, cx.instructions, cx.slot_bytes,
                        kernel, slots[:len(shapes)], types, output_names=names)
