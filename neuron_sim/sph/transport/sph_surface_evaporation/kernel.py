"""Standalone float32 SPH surface evaporation and conservative state commit."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding

_ENV = ('ambient_temperature', 'relative_humidity', 'evaporation_coefficient', 'dt')
_MASKS = ('valid', 'depleted', 'neighbors_dirty')
_TOTALS = ('total_mass_out', 'total_momentum_out', 'total_latent_out', 'total_sensible_out')
BINDING = Binding('sph_surface_evaporation',
                  ('vel', 'mass', 'temperature', 'valid', 'area', 'specific_heat', 'latent_heat',
                   *_ENV, 'exposure', 'history'),
                  ('mass', 'temperature', 'valid', 'vel', 'depleted', 'neighbors_dirty', 'requested_mass',
                   'evaporated_mass', 'momentum_out', 'latent_out', 'sensible_out', *_TOTALS, 'history'))


def emit(cx, model, constants):
    fields = cx.fields

    def vector(op, dst, src, other=None):
        cx.ops.append((op, dst.ref(), src.ref(), other.ref() if other is not None else None))
        cx.instructions['Vector'] += 1

    zero = cx.binary('fill', fields['mass'], 0.)
    initial = cx.select(fields['valid'], fields['mass'], 0.)
    active = cx.binary('greater', initial, zero)
    old = cx.select(active, fields['temperature'], 0.)
    capacity = cx.select(active, fields['specific_heat'], 1.)
    latent = cx.select(active, fields['latent_heat'], 1.)
    excess = cx.temp(model, 1)
    vector('sub_env', excess, old, fields['ambient_temperature'])
    vector('maximum', excess, excess, zero)
    request = fields['requested_mass']
    area = cx.select(active, fields['area'], 0.)
    weight = cx.select(active, fields['exposure'], 0.)
    cx.issue('mul', request, area, weight)
    cx.release(area)
    cx.release(weight)
    dry = cx.binary('fill', fields['relative_humidity'], 1.)
    cx.issue('sub', dry, dry, fields['relative_humidity'])
    cx.issue('mul_rows', request, request, fields['evaporation_coefficient'])
    cx.issue('mul_rows', request, request, dry)
    cx.release(dry)
    cx.issue('mul', request, request, excess)
    cx.issue('mul_rows', request, request, fields['dt'])

    heat_capacity = cx.binary('mul', initial, capacity)
    cx.issue('mul', excess, excess, heat_capacity)
    limit = emit_div(cx, excess, latent)
    required = cx.binary('mul', initial, latent)
    shortfall = cx.binary('greater', required, excess)
    cx.release(required)
    cx.release(excess)
    vapor = fields['evaporated_mass']
    cx.issue('copy', vapor, initial)
    cx.issue('copy_if', vapor, limit, shortfall)
    cx.release(shortfall)
    cx.release(limit)
    vector('minimum', vapor, vapor, initial)
    vector('minimum', vapor, vapor, request)
    cx.issue('sub', fields['mass'], initial, vapor)
    cx.release(initial)
    live = fields['valid']
    cx.issue('greater', live, fields['mass'], zero)
    cx.issue('sub', fields['depleted'], active, live)
    vector('any_rows', fields['neighbors_dirty'], fields['depleted'])

    loss = fields['latent_out']
    cx.issue('mul', loss, vapor, latent)
    cx.release(latent)
    safe = cx.select(active, heat_capacity, 1.)
    cx.release(heat_capacity)
    drop = emit_div(cx, loss, safe)
    cx.release(safe)
    cx.issue('sub', drop, old, drop)
    vector('max_env', drop, drop, fields['ambient_temperature'])
    cooling = cx.binary('greater', vapor, zero)
    cx.issue('copy_if', old, drop, cooling)
    for tile in (zero, drop, cooling):
        cx.release(tile)
    sensible = fields['sensible_out']
    cx.issue('mul', sensible, vapor, capacity)
    cx.issue('mul', sensible, sensible, old)
    cx.release(capacity)
    cx.issue('fill', fields['temperature'], fields['temperature'], 0.)
    cx.issue('copy_if', fields['temperature'], old, live)
    cx.release(old)

    momentum = fields['momentum_out']
    cx.issue('fill', momentum, momentum, 0.)
    vector('masked', momentum, fields['vel'], active)
    cx.release(active)
    for name in ('vel', 'history'):
        state = fields[name]
        clean = cx.temp(*state.shape, cx.dtypes[state.slot])
        cx.issue('fill', clean, clean, 0)
        vector('masked', clean, state, live)
        cx.issue('copy', state, clean)
        cx.release(clean)
    vector('scale_xyz', momentum, momentum, vapor)
    for name, source in zip(_TOTALS, (vapor, momentum, loss, sensible), strict=True):
        for component in range(source.shape[1]):
            vector('sum_rows', fields[name].cols(component), source.cols(component))


def _execute(slots, ops):
    for op, dest, left, right in ops:
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if op in ('sum_rows', 'any_rows'):
            nisa.tensor_reduce(dst=dst, data=src, op=nl.add if op == 'sum_rows' else nl.maximum,
                               axis=(2, 3), engine=nisa.vector_engine)
        elif op == 'masked':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        elif op in ('minimum', 'maximum', 'sub_env', 'max_env', 'scale_xyz'):
            other = _conv._view(slots, right)
            if op in ('sub_env', 'max_env'):
                other = other.broadcast(2, dst.shape[2])
            if op == 'scale_xyz':
                other = other.broadcast(3, 3)
            func = nl.minimum if op == 'minimum' else nl.maximum
            if op == 'sub_env':
                func = nl.subtract
            if op == 'scale_xyz':
                func = nl.multiply
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=func, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def build(m, G=1, *, history_width=1):
    """Specialize particle count and opaque 32-bit history words per particle."""
    if any(type(size) is not int or size < 1 for size in (m, history_width)):
        raise ValueError('expected positive particle count and history width')
    cx = _conv.Context(G)
    for name in dict.fromkeys(BINDING.reads + BINDING.writes):
        rows = 1 if name in (*_ENV, *_TOTALS, 'neighbors_dirty') else m
        width = 3 if name in ('vel', 'momentum_out', 'total_momentum_out') else 1
        dtype = nl.int32 if name in (*_MASKS, 'history') else nl.float32
        cx.fields[name] = cx.temp(rows, history_width if name == 'history' else width, dtype)
    emit(cx, m, ())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(cx.fields[name].slot for name in BINDING.writes)
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(indices)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(vel, mass, temperature, valid, area, specific_heat, latent_heat, ambient_temperature,
               relative_humidity, evaporation_coefficient, dt, exposure, history):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for idx, source in enumerate((vel, mass, temperature, valid, area, specific_heat, latent_heat,
                                      ambient_temperature, relative_humidity, evaporation_coefficient, dt,
                                      exposure, history)):
            nisa.dma_copy(dst=slots[idx], src=source)
        _execute(slots, ops)
        outputs = []
        for idx in indices:
            out = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[idx])
            outputs.append(out)
        return tuple(outputs)

    inputs = tuple(np.int32 if name in ('valid', 'history') else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:count], inputs)


def _prepare(vel, mass, temperature, valid, area, specific_heat, latent_heat, ambient_temperature,
             relative_humidity, evaporation_coefficient, dt, *, exposure=1, history=None):
    vel = np.asarray(vel)
    if vel.ndim != 3 or vel.shape[-1] != 3 or vel.dtype != np.float32:
        raise ValueError('expected float32 vel (env, particle, 3)')
    shape = vel.shape[:2]
    data = SimpleNamespace(nenv=len(vel), vel=vel, valid=np.asarray(valid, bool))
    data.mass, data.temperature, data.area = (np.asarray(value, np.float32) for value in (mass, temperature, area))
    if any(value.shape != shape for value in (data.mass, data.temperature, data.area, data.valid)):
        raise ValueError('particle fields must match vel')
    if not np.isfinite(data.mass[data.valid]).all() or (data.mass[data.valid] < 0).any():
        raise ValueError('expected finite nonnegative mass')
    active = data.valid & (data.mass > 0)
    for name, value in (('specific_heat', specific_heat), ('latent_heat', latent_heat), ('exposure', exposure)):
        value = np.asarray(value, np.float32)
        if value.shape not in ((), shape):
            raise ValueError('expected scalar or (env, particle)')
        setattr(data, name, np.broadcast_to(value, shape))
    for name, value in zip(_ENV, (ambient_temperature, relative_humidity, evaporation_coefficient, dt), strict=True):
        value = np.asarray(value, np.float32)
        if value.shape not in ((), (len(vel),)) or not np.isfinite(value).all() or (value < 0).any():
            raise ValueError('expected nonnegative finite scalar or (env,)')
        setattr(data, name, np.broadcast_to(value, (len(vel),)))
    for value in (vel, data.temperature, data.area, data.specific_heat, data.latent_heat, data.exposure):
        if not np.isfinite(value[active]).all():
            raise ValueError('nonfinite active particle state')
    if ((data.temperature[active] < 0).any() or (data.area[active] < 0).any()
            or (data.specific_heat[active] <= 0).any() or (data.latent_heat[active] <= 0).any()):
        raise ValueError('invalid temperature, area or heat coefficient')
    if (data.relative_humidity > 1).any() or (data.exposure[active] < 0).any() or (data.exposure[active] > 1).any():
        raise ValueError('humidity and exposure must be fractions')
    if history is None:
        data.history = np.zeros((*shape, 1), np.int32)
    else:
        history = np.asarray(history)
        if history.shape[:2] != shape or history.dtype.hasobject:
            raise ValueError('expected numeric history (env, particle, ...)')
        size = prod(history.shape[2:]) * history.itemsize
        raw = np.ascontiguousarray(history).reshape(*shape, prod(history.shape[2:])).view(np.uint8)
        data.history = np.pad(raw, ((0, 0), (0, 0), (0, (-size) % 4 if size else 4))).view(np.int32)
    return data


def _unpack(outputs, data, history):
    result = {}
    for index, name in enumerate(BINDING.writes):
        shape = (data.nenv,) if name in (*_TOTALS, 'neighbors_dirty') else data.mass.shape
        if name in ('vel', 'momentum_out', 'total_momentum_out'):
            shape = (*shape, 3)
        if not outputs:
            if name != 'history':
                result[name] = np.zeros(shape, bool if name in _MASKS else np.float32)
            elif history is not None:
                result[name] = np.empty_like(history)
            continue
        parts = [batch[index] for batch in outputs]
        array = np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
        if name == 'history':
            if history is not None:
                template = np.asarray(history)
                size = prod(template.shape[2:]) * template.itemsize
                raw = np.ascontiguousarray(array.view(np.uint8)[..., :size])
                result[name] = raw.view(template.dtype).reshape(template.shape)
            continue
        array = array.reshape(shape)
        result[name] = array.astype(bool) if name in _MASKS else array
    return result


def sph_surface_evaporation(vel, mass, temperature, valid, area, specific_heat, latent_heat,
                            ambient_temperature, relative_humidity, evaporation_coefficient, dt,
                            *, exposure=1, history=None):
    """Simulate one step, retaining the host shape and dtype of optional history."""
    data = _prepare(vel, mass, temperature, valid, area, specific_heat, latent_heat, ambient_temperature,
                    relative_humidity, evaporation_coefficient, dt, exposure=exposure, history=history)
    if not data.mass.size:
        return _unpack([], data, history)
    kernel = build(data.mass.shape[1], history_width=data.history.shape[2])
    return _unpack([kernel.simulate_batch(*args) for args in kernel.batches(data)], data, history)
