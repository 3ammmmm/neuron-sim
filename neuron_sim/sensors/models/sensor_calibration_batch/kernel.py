"""Runtime grouped calibration of three-axis sensors, with explicit frame state."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_mat_vec, emit_scale_add
from neuron_sim.types import Binding

BINDING = Binding('sensor_calibration_batch',
                  ('raw', 'temperature', 'group', 'original', 'state', 'replacement',
                   'recalibrate', 'restore', 'valid'),
                  ('reading', 'good', 'next_state'))
_FIELDS = dict(matrix=(3, 3), zero=(3,), offset_slope=(3,), gain=(3,), gain_slope=(3,), reference=())


def _select_rows(cx, dest, source, mask):
    cx.ops.append(('select_rows', dest.ref(), source.ref(), mask.ref()))
    cx.instructions['Vector'] += 1


def emit(cx, model, constants):
    """Consume resident input tiles and return reading, validity and updated group records."""
    raw, temperature, group, original, state, replacement, update, reset, valid = (
        cx.fields[name] for name in BINDING.reads)
    current = cx.binary('copy', state)
    _select_rows(cx, current, replacement, update)
    _select_rows(cx, current, original, reset)

    params = cx.temp(raw.shape[0], 22)
    cx.issue('fill', params, params, 0.)
    match = cx.temp(*group.shape)
    for index in range(current.shape[0]):
        cx.ops.append(('group_eq', match.ref(), group.ref(), index))
        cx.instructions['Vector'] += 1
        _select_rows(cx, params, current.rows(index, 1), match)
    cx.release(match)

    delta = cx.binary('sub', temperature, params.cols(21))
    centered = cx.binary('sub', raw, params.cols(9, 3))
    gain = emit_scale_add(cx, params.cols(15, 3), delta, params.cols(18, 3))
    for axis in range(3):
        drift = cx.binary('mul', delta, params.cols(12 + axis))
        cx.issue('sub', centered.cols(axis), centered.cols(axis), drift)
        cx.release(drift)
    cx.release(delta)
    cx.issue('mul', centered, centered, gain)
    cx.release(gain)
    result = emit_mat_vec(cx, params.cols(0, 9), centered)
    cx.release(centered)
    cx.release(params)

    exponent = cx.binary('mask_bits', result, 0x7f800000)
    cx.issue('le', exponent, exponent, 2.**127)
    good = cx.temp(raw.shape[0], 1)
    cx.issue('min_cols', good, exponent)
    cx.release(exponent)
    cx.issue('mul', good, good, valid)
    reading = cx.binary('fill', result, 0.)
    _select_rows(cx, reading, result, good)
    cx.release(result)
    return reading, good, current


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        if op == 'group_eq':
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'select_rows':
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            if source.shape[2] != dst.shape[2]:
                source = source.broadcast(2, dst.shape[2])
            predicate = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=source, predicate=predicate)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(nsensor, ngroup, G=1):
    """Specialize only sensor/group capacities and environments per partition."""
    if any(type(size) is not int or size < 1 for size in (nsensor, ngroup)):
        raise ValueError('expected positive sensor and group capacities')
    cx = _conv.Context(G)
    dimensions = ((nsensor, 3), (nsensor, 1), (nsensor, 1), *((ngroup, 22),) * 3,
                  (ngroup, 1), (ngroup, 1), (nsensor, 1))
    for name, shape in zip(BINDING.reads, dimensions, strict=True):
        cx.fields[name] = cx.temp(*shape)
    outputs = tuple(tile.slot for tile in emit(cx, None, ()))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(dimensions) + len(outputs)

    @nki.jit
    def kernel(raw, temperature, group, original, state, replacement, recalibrate, restore, valid):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        inputs = (raw, temperature, group, original, state, replacement, recalibrate, restore, valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(dimensions)])


def _pack(params, prefix):
    if params.keys() != _FIELDS.keys():
        raise ValueError('unexpected calibration fields')
    parts = []
    for name, tail in _FIELDS.items():
        value = params[name]
        if value.shape != prefix + tail or value.dtype != np.float32:
            raise ValueError(f'expected float32 {name} with shape {prefix + tail}')
        parts.append(value.reshape(*prefix, prod(tail)))
    return np.concatenate(parts, axis=-1)


def run(raw, temperature, group, original, *, state=None, replacement=None, recalibrate=None,
        restore=None, valid=None, G=1):
    """Pack calibration arrays, simulate physical batches and unpack the three outputs."""
    if raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype != np.float32:
        raise ValueError('expected float32 raw (E,S,3)')
    nenv, nsensor = raw.shape[:2]
    if temperature.shape != (nenv, nsensor) or temperature.dtype != np.float32:
        raise ValueError('expected float32 temperature (E,S)')
    if valid is None:
        valid = np.ones(temperature.shape, bool)
    if valid.dtype != bool or valid.shape != temperature.shape:
        raise ValueError('expected boolean valid (E,S)')
    if (replacement is None) != (recalibrate is None):
        raise ValueError('provide replacement and recalibrate together')
    if 'reference' not in original or original['reference'].ndim != 1:
        raise ValueError('expected reference (G,)')
    ngroup = len(original['reference'])
    group = np.asarray(group)
    if (group.shape != (nsensor,) or group.dtype.kind not in 'iu'
            or any(not 0 <= index < ngroup for index in group)):
        raise ValueError('invalid sensor group indices')
    prefix = (nenv, ngroup)

    def mask(value):
        if value is None:
            return np.zeros(prefix, bool)
        if value.dtype != bool or value.shape not in ((nenv,), prefix):
            raise ValueError('expected boolean selection (E,) or (E,G)')
        return np.broadcast_to(value[:, None] if value.ndim == 1 else value, prefix)

    baseline = np.broadcast_to(_pack(original, (ngroup,)), (*prefix, 22))
    data = SimpleNamespace(nenv=nenv, raw=raw, temperature=temperature, group=np.broadcast_to(group, temperature.shape),
                           original=baseline, state=baseline if state is None else _pack(state, prefix),
                           replacement=baseline if replacement is None else _pack(replacement, prefix),
                           recalibrate=mask(recalibrate), restore=mask(restore), valid=valid)
    kernel = build(max(1, nsensor), max(1, ngroup), G)
    if not nsensor:
        for name in kernel.reads:
            value = getattr(data, name)
            if not value.shape[1]:
                setattr(data, name, np.zeros((nenv, 1, *value.shape[2:]), value.dtype))
    reading = np.empty_like(raw)
    good = np.empty(temperature.shape, bool)
    current = np.empty_like(baseline)
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        size = min(width, nenv - start)
        for dest, output in zip((reading, good, current), kernel.simulate_batch(*args), strict=True):
            dest[start:start + size] = output.reshape(width, -1, *dest.shape[2:])[:size, :dest.shape[1]]
    next_state = {}
    start = 0
    for name, tail in _FIELDS.items():
        stop = start + prod(tail)
        next_state[name] = current[..., start:stop].reshape(*prefix, *tail)
        start = stop
    return reading, good, next_state
