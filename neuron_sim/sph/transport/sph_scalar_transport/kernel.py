"""Conservative SPH scalar transport over runtime neighbor slots."""

from math import isfinite, pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div, emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('sph_scalar_transport',
                  ('pos', 'mass', 'density', 'concentration', 'smoothing_length', 'diffusivity', 'dt',
                   'valid', 'pair', 'pair_valid', 'fixed', 'cumulative_exchange'),
                  ('concentration', 'pair_exchange', 'exchange', 'cumulative_exchange', 'boundary_exchange'))


def _vector(cx, op, dst, source, other=None):
    cx.ops.append((op, dst.ref(), source.ref(), other.ref() if isinstance(other, _conv.Tile) else other))
    cx.instructions['Vector'] += 1
    return dst


def execute_ops(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        source = _conv._view(slots, left)
        if op == 'match':
            nisa.tensor_scalar(dst=dst, data=source, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op == 'gather_row':
            mask = _conv._view(slots, right).view(nl.uint32)
            nisa.tensor_copy_predicated(dst=dst, src=source.broadcast(2, dst.shape[2]),
                                        predicate=mask.broadcast(3, dst.shape[3]))
        elif op == 'expand':
            nisa.tensor_copy(dst=dst, src=source.broadcast(right, dst.shape[right]), engine=nisa.vector_engine)
        elif op == 'signed':
            sign = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=source, data2=sign, op=nl.multiply, engine=nisa.vector_engine)
        elif op == 'sum_rows':
            nisa.tensor_reduce(dst=dst.permute((0, 1, 3, 2)), data=source.permute((0, 1, 3, 2)),
                               op=nl.add, axis=(3,), engine=nisa.vector_engine)
        elif op == 'minimum':
            nisa.tensor_tensor(dst=dst, data1=source, data2=_conv._view(slots, right), op=nl.minimum,
                               engine=nisa.vector_engine)
        elif op in ('positive', 'cap'):
            func = nl.maximum if op == 'positive' else nl.minimum
            nisa.tensor_scalar(dst=dst, data=source, op0=func, operand0=right, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def _expand(cx, value, width):
    return _vector(cx, 'expand', cx.temp(value.shape[0], width), value, 3)


def _match(cx, end, particle):
    ids = cx.fields['pair'].cols(end)
    return _vector(cx, 'match', cx.temp(*ids.shape), ids, particle)


def _gather(cx, values, end):
    gathered = cx.temp(cx.fields['pair'].shape[0], values.shape[1])
    cx.issue('fill', gathered, gathered, 0.)
    for particle in range(values.shape[0]):
        mask = _match(cx, end, particle)
        _vector(cx, 'gather_row', gathered, values.rows(particle, 1), mask)
        cx.release(mask)
    return gathered


def _signed(cx, values, particle):
    first, second = (_match(cx, end, particle) for end in range(2))
    cx.issue('sub', first, first, second)
    signed = _vector(cx, 'signed', cx.temp(*values.shape), values, first)
    _release(cx, first, second)
    return signed


def _particles(cx):
    fields = cx.fields
    mass, density, field = (fields[name] for name in ('mass', 'density', 'concentration'))
    count, channels = field.shape
    active = cx.binary('copy', fields['valid'])
    zero = cx.binary('fill', mass, 0.)
    for value in (mass, density):
        cx.issue('mul', active, active, cx.binary('greater', value, zero))
    for value in (mass, density, *(fields['pos'].cols(axis) for axis in range(3))):
        exponent = cx.binary('mask_bits', value, 0x7f800000)
        cx.issue('lt', exponent, exponent, float('inf'))
        cx.issue('mul', active, active, exponent)
        cx.release(exponent)
    state = cx.temp(count, 7 + channels)
    cx.issue('fill', state, state, 0.)
    for axis in range(3):
        cx.issue('copy_if', state.cols(axis), fields['pos'].cols(axis), active)
    cx.issue('copy_if', state.cols(3), mass, active)
    cx.issue('copy', state.cols(4), emit_recip(cx, cx.select(active, density, 1.)))
    cx.issue('copy', state.cols(5), fields['fixed'])
    cx.issue('copy', state.cols(6), active)
    cx.issue('copy_if', state.cols(7, channels), field, _expand(cx, active, channels))
    return state


def _requests(cx, left, right, channels):
    fields = cx.fields
    radius = fields['smoothing_length']
    cube = cx.binary('mul', cx.binary('mul', radius), radius)
    factor = emit_div(cx, cx.binary('fill', radius, 45 / pi), cx.binary('mul', cube))
    delta = cx.binary('sub', left.cols(0, 3), right.cols(0, 3))
    squared = emit_dot3(cx, delta, delta)
    safe = cx.select(cx.binary('greater', squared, cx.binary('fill', squared, 0.)), squared, 1.)
    distance = cx.binary('mul', squared, emit_rsqrt(cx, safe))
    kernel = _vector(cx, 'expand', cx.temp(*distance.shape), radius, 2)
    cx.issue('sub', kernel, kernel, distance)
    _vector(cx, 'positive', kernel, kernel, 0.)
    cx.issue('mul_rows', kernel, kernel, factor)
    weight = cx.binary('add', left.cols(4), right.cols(4))
    cx.issue('scale', weight, weight, .5)
    cx.issue('mul', weight, weight, cx.binary('mul', left.cols(3), right.cols(3)))
    cx.issue('mul_rows', weight, weight, fields['dt'])
    cx.issue('mul', weight, weight, kernel)
    active = cx.binary('mul', left.cols(6), right.cols(6))
    cx.issue('mul', active, active, cx.binary('copy', fields['pair_valid']))
    both = cx.binary('mul', left.cols(5), right.cols(5))
    cx.issue('mul', active, active, cx.binary('lt', both, 1.))
    raw = _expand(cx, cx.select(active, weight, 0.), channels)
    cx.issue('mul_rows', raw, raw, fields['diffusivity'])
    cx.issue('mul', raw, raw, cx.binary('sub', right.cols(7, channels), left.cols(7, channels)))
    return raw, active


def _budgets(cx, state, raw):
    channels = raw.shape[1]
    demand = cx.temp(state.shape[0], 2 * channels)
    for particle in range(state.shape[0]):
        signed = _signed(cx, raw, particle)
        for direction in range(2):
            positive = _vector(cx, 'positive', cx.temp(*raw.shape), signed, 0.)
            dest = demand.rows(particle, 1).cols(direction * channels, channels)
            _vector(cx, 'sum_rows', dest, positive)
            cx.release(positive)
            if direction == 0:
                cx.issue('neg', signed, signed)
        cx.release(signed)
    capacity = cx.binary('fill', demand, 1.)
    field = state.cols(7, channels)
    take = capacity.cols(0, channels)
    cx.issue('sub', take, take, field)
    cx.issue('copy', capacity.cols(channels, channels), field)
    cx.issue('mul', capacity, capacity, _expand(cx, state.cols(3), 2 * channels))
    limited = cx.binary('greater', demand, capacity)
    free = cx.binary('lt', state.cols(5), 1.)
    cx.issue('mul', limited, limited, _expand(cx, free, 2 * channels))
    ratio = emit_div(cx, capacity, cx.select(limited, demand, 1.))
    return cx.select(limited, ratio, 1.)


def emit(cx, model, constants):
    fields = cx.fields
    count, channels = fields['concentration'].shape
    state = _particles(cx)
    left, right = (_gather(cx, state, end) for end in range(2))
    raw, active = _requests(cx, left, right, channels)
    _release(cx, left, right)
    ratios = _budgets(cx, state, raw)
    positive = cx.binary('greater', raw, cx.binary('fill', raw, 0.))
    limits = []
    for end in range(2):
        scales = _gather(cx, ratios, end)
        limits.append(cx.select(positive, scales.cols(end * channels, channels),
                                scales.cols((1 - end) * channels, channels)))
        cx.release(scales)
    limit = _vector(cx, 'minimum', cx.temp(*raw.shape), limits[0], limits[1])
    pairs = fields['pair_exchange']
    transfer = pairs.cols(0, channels)
    cx.issue('mul', raw, raw, limit)
    mask = _expand(cx, active, channels)
    cx.issue('fill', pairs, pairs, 0.)
    cx.issue('copy_if', transfer, raw, mask)
    cx.issue('neg', raw, raw)
    cx.issue('copy_if', pairs.cols(channels, channels), raw, mask)
    _release(cx, raw, mask, active, positive, ratios, limit, *limits)
    net = fields['exchange']
    for particle in range(count):
        signed = _signed(cx, transfer, particle)
        _vector(cx, 'sum_rows', net.rows(particle, 1), signed)
        cx.release(signed)
    fixed = _expand(cx, state.cols(5), channels)
    boundary = fields['boundary_exchange']
    _vector(cx, 'sum_rows', boundary, cx.select(fixed, net, 0.))
    cx.issue('neg', boundary, boundary)
    changed = cx.binary('greater', cx.binary('abs', net), cx.binary('fill', net, 0.))
    history = fields['cumulative_exchange']
    cx.issue('copy_if', history, cx.binary('add', history, net), changed)
    moving = cx.binary('mul', changed, cx.binary('lt', fixed, 1.))
    mass = cx.select(moving, _expand(cx, state.cols(3), channels), 1.)
    updated = cx.binary('add', state.cols(7, channels), emit_div(cx, net, mass))
    _vector(cx, 'positive', updated, updated, 0.)
    _vector(cx, 'cap', updated, updated, 1.)
    cx.issue('copy_if', fields['concentration'], updated, moving)


def build(nparticle, nslot, nchannel, G=1):
    """Specialize physical capacities only; all transport parameters remain runtime inputs."""
    if any(type(size) is not int or size < 1 for size in (nparticle, nslot, nchannel)):
        raise ValueError('expected positive particle, slot and channel capacities')
    cx = _conv.Context(G)
    particle = (nparticle, 1)
    field = (nparticle, nchannel)
    shapes_in = ((nparticle, 3), particle, particle, field, (1, 1), (1, nchannel), (1, 1),
                 particle, (nslot, 2), (nslot, 1), particle, field)
    types = (np.float32,) * 7 + (np.int32,) * 4 + (np.float32,)
    for name, shape, dtype in zip(BINDING.reads, shapes_in, types, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if dtype == np.int32 else nl.float32)
    cx.fields.update(pair_exchange=cx.temp(nslot, 2 * nchannel), exchange=cx.temp(*field),
                     boundary_exchange=cx.temp(1, nchannel))
    emit(cx, None, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(types) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
               fixed, cumulative_exchange):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        inputs = (pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
                  fixed, cumulative_exchange)
        for idx, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[idx], src=source)
        execute_ops(slots, ops)
        results = []
        for idx in outputs:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types)


def _pack(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
          fixed=None, cumulative_exchange=None):
    pos = np.asarray(pos)
    if pos.dtype != np.float32 or pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError('expected float32 pos (environment, particle, 3)')
    nenv, count = pos.shape[:2]
    mass, density, field = (np.asarray(value, np.float32) for value in (mass, density, concentration))
    valid = np.asarray(valid, bool)
    fixed = np.zeros_like(valid) if fixed is None else np.asarray(fixed, bool)
    if not mass.shape == density.shape == valid.shape == fixed.shape == pos.shape[:2]:
        raise ValueError('particle fields must match pos')
    if field.ndim != 3 or field.shape[:2] != mass.shape or not field.shape[2]:
        raise ValueError('expected concentration (environment, particle, channel)')
    history = np.zeros_like(field) if cumulative_exchange is None else np.asarray(cumulative_exchange, np.float32)
    if history.shape != field.shape:
        raise ValueError('history must match concentration')
    radius = np.asarray(smoothing_length, np.float32)
    coefficient = np.broadcast_to(np.asarray(diffusivity, np.float32), (field.shape[2],))
    step = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if radius.ndim or not np.isfinite(radius) or radius <= 0:
        raise ValueError('expected positive finite smoothing_length')
    if any(not isfinite(value) or value < 0 for values in (coefficient, step) for value in values):
        raise ValueError('expected finite nonnegative diffusivity and dt')
    pair, enabled = np.asarray(pair), np.asarray(pair_valid, bool)
    if (enabled.ndim != 2 or len(enabled) != nenv or pair.shape != (*enabled.shape, 2)
            or pair.dtype.kind not in 'iu'):
        raise ValueError('expected integer pair (environment, slot, 2)')
    if any(not (0 <= first < count and 0 <= second < count and first != second) for first, second in pair[enabled]):
        raise ValueError('enabled pairs require distinct local particle IDs')
    for env, particle in zip(*np.nonzero(valid), strict=True):
        weight, rho = mass[env, particle], density[env, particle]
        if (0 < weight < float('inf') and 0 < rho < float('inf') and all(map(isfinite, pos[env, particle]))
                and not all(0 <= value <= 1 for value in field[env, particle])):
            raise ValueError('active concentrations must be in [0,1]')
    if not enabled.shape[1]:
        pair, enabled = np.zeros((nenv, 1, 2), np.int32), np.zeros((nenv, 1), bool)
    if not count:
        pos = np.zeros((nenv, 1, 3), np.float32)
        mass = density = np.zeros((nenv, 1), np.float32)
        valid = fixed = np.zeros((nenv, 1), bool)
        field = history = np.zeros((nenv, 1, field.shape[2]), np.float32)
    return SimpleNamespace(nenv=nenv, pos=pos, mass=mass, density=density, concentration=field,
                           smoothing_length=np.broadcast_to(radius, (nenv,)), dt=step, valid=valid,
                           diffusivity=np.broadcast_to(coefficient, (nenv, field.shape[2])), pair=pair,
                           pair_valid=enabled, fixed=fixed, cumulative_exchange=history)


def run(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
        fixed=None, cumulative_exchange=None, *, G=1):
    """Launch the NKI simulator and unpack the five logical fields."""
    data = _pack(pos, mass, density, concentration, smoothing_length, diffusivity, dt, valid, pair, pair_valid,
                 fixed, cumulative_exchange)
    nenv, count, channels = data.concentration.shape
    slots = data.pair.shape[1]
    kernel = build(count, slots, channels, G)
    result = dict(concentration=np.empty_like(data.concentration),
                  pair_exchange=np.empty((nenv, slots, 2, channels), np.float32),
                  exchange=np.empty_like(data.concentration), cumulative_exchange=np.empty_like(data.concentration),
                  boundary_exchange=np.empty((nenv, channels), np.float32))
    width = 128 * G
    for batch, args in enumerate(kernel.batches(data)):
        start = batch * width
        for name, output in zip(kernel.writes, kernel.simulate_batch(*args), strict=True):
            dest = result[name][start:start + width]
            dest[:] = output.reshape(width, *dest.shape[1:])[:len(dest)]
    for name in ('concentration', 'exchange', 'cumulative_exchange'):
        result[name] = result[name][:, :np.shape(pos)[1]]
    result['pair_exchange'] = result['pair_exchange'][:, :np.shape(pair)[1]]
    return result
