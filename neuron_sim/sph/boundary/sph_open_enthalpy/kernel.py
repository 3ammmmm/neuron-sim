"""Fixed-capacity SPH openings, with per-lane ordered device claims."""

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.types import Binding

BINDING = Binding('sph_open_enthalpy',
                  ('state', 'planes', 'samples', 'rate', 'dt', 'budget', 'cursor', 'next_id', 'reset'),
                  ('state', 'removed', 'inlet', 'emitted', 'unmet', 'overflow', 'budget', 'cursor', 'next_id',
                   'mass_in', 'mass_out', 'momentum_in', 'momentum_out', 'enthalpy_in', 'enthalpy_out',
                   'species_in', 'species_out'))
_CORE = ('pos', 'vel', 'concentration', 'mass', 'temperature', 'heat_capacity', 'material_id')
_BASE = 65536


def _digits(dtype):
    if dtype.kind in 'iu':
        return (dtype.itemsize + 1) // 2
    if dtype in (np.float32, np.bool_):
        return 1
    raise TypeError(f'unsupported particle dtype {dtype}')


def _pack(array, axes):
    flat = array.reshape(*array.shape[:axes], prod(array.shape[axes:]))
    if flat.dtype.kind not in 'iu':
        return flat.astype(np.float32, copy=False)
    words = flat.astype(np.uint64)
    return np.concatenate([((words >> (16 * index)) & 65535).astype(np.float32)
                           for index in range(_digits(array.dtype))], axis=-1)


def _unpack(data, dtype, shape):
    if dtype.kind in 'iu':
        words = np.split(data.astype(np.uint64), _digits(dtype), axis=-1)
        data = sum(word << (16 * index) for index, word in enumerate(words))
    return data.astype(dtype, copy=False).reshape(shape)


@dataclass(frozen=True)
class Layout:
    slots: int
    planes: int
    sources: int
    cycle: int
    channels: int
    fields: tuple

    @property
    def width(self):
        return sum(width for _, width in self.fields)

    @property
    def inputs(self):
        return (6 + self.planes * 4 + self.sources * (10 + self.cycle * self.width)
                + self.slots * (self.width + 5))

    @property
    def outputs(self):
        return self.slots * (self.width + 7) + self.sources * 11 + 6 + 2 * (5 + self.channels)


def emit(cx, model, constants=()):
    """Emit a static slot scan. Each lane owns its budgets, cursors and event masks."""
    source, result = cx.fields['inputs'], cx.fields['outputs']
    read = write = 0
    binary = cx.binary

    def take(size=1):
        nonlocal read
        block = source.rows(read, size)
        read += size
        return block

    def put(block):
        nonlocal write
        size = block.shape[0]
        cx.issue('copy', result.rows(write, size), block)
        write += size

    def fill(value, size=1):
        tile = cx.temp(size, 1)
        cx.issue('fill', tile, tile, float(value))
        return tile

    def nearest(value):
        rounded = cx.temp(1, 1, nl.int32)
        cx.issue('copy', rounded, value)
        return binary('copy', rounded)

    def increment(words, carry, radix=_BASE):
        updated = cx.temp(*words.shape)
        for index in range(words.shape[0]):
            total = binary('add', words.rows(index, 1), carry)
            if radix == 256 and model.slots >= 256 and index == 0:
                quotient = binary('scale', total, 1. / 256)
                approx = nearest(quotient)
                carry = binary('sub', approx, binary('greater', approx, quotient))
            else:
                carry = binary('ge', total, radix)
            cx.issue('sub', updated.rows(index, 1), total, binary('scale', carry, float(radix)))
        return updated

    def cycle_position(cursor):
        """Reduce base-256 digits with static weights, then correct the rounded quotient."""
        cycle = model.cycle
        total = fill(0)
        for index in range(8):
            weight = pow(256, index, cycle)
            if weight:
                term = binary('scale', cursor.rows(index, 1), float(weight))
                cx.issue('add', total, total, term)
        quotient = nearest(binary('scale', total, 1. / cycle))
        remainder = binary('sub', total, binary('scale', quotient, float(cycle)))
        return binary('add', remainder, binary('scale', binary('lt', remainder, 0.), float(cycle)))

    width = model.width
    vector = 3 + model.channels
    mass_index = 3 + vector
    ones = fill(1, width)
    empty = fill(0, width)
    material = empty.rows(mass_index + 3, dict(model.fields)['material_id'])
    cx.issue('fill', material, material, 65535.)
    missing_id = fill(65535, 4)
    reset, step = take(), take()
    running = binary('lt', reset, 1.)
    identity = cx.select(binary('mul_rows', ones.rows(0, 4), running), take(4), 0.)
    planes = [take(4) for _ in range(model.planes)]
    credit, phase, cursors, emitted, records = [], [], [], [], []
    invalid_budget = fill(0)
    for _ in range(model.sources):
        available = binary('add', take(), binary('mul', take(), step))
        credit.append(cx.select(running, available, 0.))
        cx.issue('add', invalid_budget, invalid_budget, binary('greater', credit[-1], fill(2**24)))
        cursors.append(cx.select(binary('mul_rows', ones.rows(0, 8), running), take(8), 0.))
        phase.append(cycle_position(cursors[-1]))
        emitted.append(fill(0))
        records.append([take(width) for _ in range(model.cycle)])

    incoming, outgoing = fill(0, vector + 2), fill(0, vector + 2)

    def book(accumulator, record, event):
        safe = cx.select(binary('mul_rows', ones, event), record, 0.)
        mass = safe.rows(mass_index, 1)
        weighted = binary('mul_rows', safe.rows(3, vector), mass)
        heat = binary('mul', safe.rows(mass_index + 1, 1), safe.rows(mass_index + 2, 1))
        for offset, term in ((0, mass), (1, heat), (2, weighted)):
            target = accumulator.rows(offset, term.shape[0])
            cx.issue('add', target, target, term)

    for _ in range(model.slots):
        old, valid, old_id = take(width), take(), take(4)
        crossed = fill(0)
        for plane in planes:
            terms = binary('mul', old.rows(0, 3), plane.rows(0, 3))
            dot = binary('add', binary('add', terms.rows(0, 1), terms.rows(1, 1)), terms.rows(2, 1))
            hit = binary('greater', dot, plane.rows(3, 1))
            cx.issue('add', crossed, crossed, hit)
        active = binary('mul', running, valid)
        removed = binary('mul', active, binary('ge', crossed, 1.))
        book(outgoing, old, removed)
        clear = binary('add', removed, reset)
        clear_mask = binary('mul_rows', ones, clear)
        current = cx.select(clear_mask, empty, old)
        particle = cx.select(clear_mask.rows(0, 4), missing_id, old_id)
        occupied = binary('sub', active, removed)
        inlet = fill(-1)
        for index in range(model.sources):
            free = binary('lt', occupied, 1.)
            claim = binary('mul', free, binary('ge', credit[index], 1.))
            for sample, record in enumerate(records[index]):
                match = binary('sub', binary('ge', phase[index], float(sample)),
                               binary('ge', phase[index], float(sample + 1)))
                mask = binary('mul_rows', ones, binary('mul', claim, match))
                cx.issue('copy_if', current, record, mask)
            cx.issue('copy_if', inlet, fill(index), claim)
            cx.issue('add', occupied, occupied, claim)
            cx.issue('add', emitted[index], emitted[index], claim)
            cx.issue('sub', credit[index], credit[index], claim)
            advanced = binary('add', phase[index], claim)
            wrap = binary('ge', advanced, float(model.cycle))
            phase[index] = binary('sub', advanced, binary('scale', wrap, float(model.cycle)))
        born = binary('ge', inlet, 0.)
        cx.issue('copy_if', particle, identity, binary('mul_rows', ones.rows(0, 4), born))
        identity = increment(identity, born)
        book(incoming, current, born)
        for block in (current, occupied, particle, removed, inlet):
            put(block)

    overflow = fill(0)
    for index, balance in enumerate(credit):
        rounded = nearest(balance)
        unmet = binary('sub', rounded, binary('greater', rounded, balance))
        cx.issue('add', overflow, overflow, binary('ge', unmet, 1.))
        for block in (balance, emitted[index], unmet, increment(cursors[index], emitted[index], 256)):
            put(block)
    for block in (identity, binary('ge', overflow, 1.), invalid_budget, incoming, outgoing):
        put(block)
    assert read == model.inputs and write == model.outputs


def build(m, G=1):
    cx = conv.Context(G)
    cx.fields['inputs'] = cx.temp(m.inputs, 1)
    cx.fields['outputs'] = cx.temp(m.outputs, 1)
    emit(cx, m)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += 2

    @nki.jit
    def kernel(inputs):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=inputs)
        conv.execute_ops(slots, ops)
        outputs = nl.ndarray(shapes[1], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=outputs, src=slots[1])
        return outputs

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:1], input_names=('inputs',), output_names=('outputs',))


def _validate(fields, active):
    shape = fields['mass'].shape
    for name in _CORE:
        field = fields[name]
        if name == 'concentration':
            if field.shape[:-1] != shape or not field.shape[-1]:
                raise ValueError('expected one or more concentration channels')
        elif field.shape != (shape + (3,) if name in ('pos', 'vel') else shape):
            raise ValueError(f'invalid {name} shape')
        values = field[active]
        if name == 'material_id':
            if field.dtype.kind != 'i' or (values < 0).any():
                raise ValueError('invalid material ID')
        elif field.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f'expected finite float32 {name}')
        elif name in ('mass', 'heat_capacity') and (values <= 0).any():
            raise ValueError(f'expected positive {name}')
        elif name == 'concentration' and ((values < 0).any() or (values > 1).any()):
            raise ValueError('expected concentration in [0,1]')


def prepare(state, planes, samples, rate, dt, budget, cursor, next_id, reset=False, *, history_fields=()):
    """Pack records without evaluating occupancy, crossings, demand or assignment."""
    nenv, slots = state['valid'].shape
    batch, sources, cycle = samples['mass'].shape
    if batch != nenv or (sources and not cycle):
        raise ValueError('invalid sample batch or empty cycle')
    if state['pos'].dtype != np.float32 or state['particle_id'].dtype != np.int64 or state['valid'].dtype != bool:
        raise TypeError('expected float32 positions, int64 identities and boolean validity')
    if state['particle_id'].shape != (nenv, slots):
        raise ValueError('invalid particle identity shape')
    reset = np.broadcast_to(np.asarray(reset, bool), (nenv,))
    _validate(state, state['valid'] & ~reset[:, None])
    _validate(samples, ~reset)
    history = set(history_fields) | ({'cumulative_exchange'} & state.keys())
    names = (*_CORE, *sorted(state.keys() - set(_CORE) - {'valid', 'particle_id'}))
    if not history <= set(names) or samples.keys() != set(names) - history or history.intersection(_CORE):
        raise ValueError('expected complete samples except for state-only history')
    fields, particles, records = [], [], []
    for name in names:
        field = state[name]
        shape = (nenv, sources, cycle, *field.shape[2:])
        record = np.zeros(shape, field.dtype) if name in history else samples[name]
        if field.shape[:2] != (nenv, slots) or record.shape != shape or record.dtype != field.dtype:
            raise ValueError(f'incompatible {name} records')
        particles.append(_pack(field, 2))
        records.append(_pack(record, 3))
        fields.append((name, particles[-1].shape[-1]))
    planes = np.asarray(planes, np.float32)
    if (planes.ndim != 2 or planes.shape[1] != 4 or not np.isfinite(planes).all()
            or not planes[:, :3].any(axis=1).all()):
        raise ValueError('expected finite planes with nonzero normals')
    model = Layout(slots, len(planes), sources, cycle, state['concentration'].shape[2], tuple(fields))
    cursor, next_id = np.asarray(cursor), np.asarray(next_id)
    budget = np.asarray(budget, np.float32)
    if budget.shape != (nenv, sources) or cursor.shape != budget.shape or next_id.shape != (nenv,):
        raise ValueError('invalid inlet or next ID shape')
    if cursor.dtype != np.int64 or next_id.dtype != np.int64 or (cursor < 0).any() or (next_id < 0).any():
        raise ValueError('expected nonnegative int64 cursors and next IDs')
    digits = np.ascontiguousarray(cursor[..., None]).view(np.uint8).astype(np.float32)
    rates = np.broadcast_to(np.asarray(rate, np.float32), (nenv, sources))
    dt = np.broadcast_to(np.asarray(dt, np.float32), (nenv,))
    if any(not np.isfinite(field).all() or (field < 0).any() for field in (budget, rates, dt)):
        raise ValueError('expected finite nonnegative budget, rate and dt')
    control = np.stack((budget, rates), axis=-1).astype(np.float32)
    samples_flat = np.concatenate(records, axis=-1).reshape(nenv, sources, cycle * model.width)
    inlets = np.concatenate((control, digits, samples_flat), axis=-1)
    slots_flat = np.concatenate((*particles, state['valid'][..., None], _pack(state['particle_id'], 2)), axis=-1)
    header = np.stack((reset, dt), axis=-1)
    inputs = np.concatenate((header, _pack(next_id, 1),
                             np.broadcast_to(planes.reshape(-1), (nenv, 4 * model.planes)),
                             inlets.reshape(nenv, sources * inlets.shape[-1]),
                             slots_flat.reshape(nenv, slots * slots_flat.shape[-1])), axis=1)
    return model, SimpleNamespace(nenv=nenv, inputs=inputs)


def unpack(model, state, batches):
    nenv = len(state['valid'])
    rows = (np.concatenate(batches).reshape(-1, model.outputs)[:nenv] if batches
            else np.empty((0, model.outputs), np.float32))
    end = model.slots * (model.width + 7)
    slots = rows[:, :end].reshape(nenv, model.slots, model.width + 7)
    updated = {}
    start = 0
    for name, width in model.fields:
        updated[name] = _unpack(slots[..., start:start + width], state[name].dtype, state[name].shape)
        start += width
    updated['valid'] = slots[..., start].astype(bool)
    updated['particle_id'] = _unpack(slots[..., start + 1:start + 5], np.dtype('int64'), (nenv, model.slots))
    inlets = rows[:, end:end + 11 * model.sources].reshape(nenv, model.sources, 11)
    cursor = np.ascontiguousarray(inlets[..., 3:], dtype=np.uint8).view(np.int64).reshape(nenv, model.sources)
    tail = rows[:, end + 11 * model.sources:]
    if tail[:, 5].any():
        raise ValueError('budget exceeds consecutive integer precision')
    result = dict(state=updated, removed=slots[..., -2].astype(bool), inlet=slots[..., -1].astype(np.int64),
                  budget=inlets[..., 0], emitted=inlets[..., 1].astype(np.int64), unmet=inlets[..., 2].astype(np.int64),
                  cursor=cursor,
                  next_id=_unpack(tail[:, :4], np.dtype('int64'), (nenv,)), overflow=tail[:, 4].astype(bool))
    if (result['next_id'] < 0).any() or (result['cursor'] < 0).any():
        raise OverflowError('cursor or particle ID exhausted')
    for direction, flux in zip(('in', 'out'), np.split(tail[:, 6:], 2, axis=1), strict=True):
        result[f'mass_{direction}'] = flux[:, 0]
        result[f'enthalpy_{direction}'] = flux[:, 1]
        result[f'momentum_{direction}'] = flux[:, 2:5]
        result[f'species_{direction}'] = flux[:, 5:]
    return result


def sph_open_enthalpy(state, planes, samples, rate, dt, budget, cursor, next_id, reset=False, *, history_fields=()):
    model, data = prepare(state, planes, samples, rate, dt, budget, cursor, next_id, reset,
                          history_fields=history_fields)
    kernel = build(model)
    return unpack(model, state, [kernel.simulate_batch(*args) for args in kernel.batches(data)])
