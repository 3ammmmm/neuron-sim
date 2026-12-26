"""Batched one-shot dwell events with per-environment lifetimes."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('view_dwell_events',
                  ('observation', 'enter', 'exit', 'dwell', 'dt', 'generation', 'old_generation',
                   'old_active', 'old_elapsed', 'old_fired', 'valid', 'reset'),
                  ('generation', 'active', 'elapsed', 'fired', 'pulse'))


class DwellState(NamedTuple):
    generation: np.ndarray
    active: np.ndarray
    elapsed: np.ndarray
    fired: np.ndarray


class DwellResult(NamedTuple):
    state: DwellState
    pulse: np.ndarray


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'finite':
            nisa.activation(dst=_conv._view(slots, dest), data=_conv._view(slots, left), op=nl.is_finite)
        elif kind in ('equal', 'at_least'):
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.equal if kind == 'equal' else nl.greater_equal,
                               engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx):
    """Borrow the input snapshot and return committed SBUF tiles in binding order."""
    fields = cx.fields
    op = cx.binary

    def compare(kind, left, right=None):
        result = cx.temp(*left.shape)
        cx.ops.append((kind, result.ref(), left.ref(), right.ref() if right else None))
        cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
        return result

    match = compare('equal', fields['generation'], fields['old_generation'])
    same = cx.temp(1, 1)
    cx.issue('min_cols', same, match)
    cx.release(match)
    retain = op('lt', fields['reset'], .5)
    cx.issue('mul_rows', retain, retain, same)
    cx.release(same)
    active = op('mul', retain, fields['old_active'])
    fired = op('mul', retain, fields['old_fired'])
    history = cx.select(retain, fields['old_elapsed'], 0.)
    cx.release(retain)

    sample = fields['observation']
    usable = compare('finite', sample)
    cx.issue('mul', usable, usable, fields['valid'])
    entering = compare('at_least', sample, fields['enter'])
    staying = op('greater', sample, fields['exit'])
    cx.issue('copy_if', entering, staying, active)
    cx.issue('copy_if', active, entering, usable)
    cx.release(entering)
    cx.release(staying)

    counting = op('mul', active, usable)
    cx.release(usable)
    increment = op('mul_rows', counting, fields['dt'])
    elapsed = cx.select(active, history, 0.)
    cx.release(history)
    cx.issue('add', elapsed, elapsed, increment)
    cx.release(increment)
    reached = compare('at_least', elapsed, fields['dwell'])
    armed = op('lt', fired, .5)
    cx.issue('mul', reached, reached, counting)
    cx.issue('mul', reached, reached, armed)
    cx.release(counting)
    cx.release(armed)
    cx.issue('mul', fired, fired, active)
    cx.issue('add', fired, fired, reached)

    def bits(mask):
        result = cx.temp(*mask.shape, nl.int32)
        cx.issue('copy', result, mask)
        cx.release(mask)
        return result

    return fields['generation'], bits(active), elapsed, bits(fired), bits(reached)


class DwellKernel(_conv.Kernel):
    def advance(self, launch, observation, enter, exit, dwell, dt, *, generation, state=None, valid=None, reset=None):
        observation = np.asarray(observation)
        channels = self.shapes[0][2]
        if observation.dtype != np.float32 or observation.shape[1:] != (channels,):
            raise ValueError('expected float32 observations with the built channel count')
        count = len(observation)
        generation = np.asarray(generation)

        def words(ids):
            if ids.shape != (count,) or ids.dtype.kind not in 'iu':
                raise ValueError('expected an integer generation per row')
            return np.ascontiguousarray(ids, dtype='<u8').reshape(count, 1).view('<u2')

        def parameter(value, size):
            value = np.asarray(value, np.float32)
            if value.shape not in ((), (size,)) or not np.isfinite(value).all():
                raise ValueError('invalid scalar or vector parameter')
            return np.broadcast_to(value, (size,))

        def mask(value, default):
            if value is None:
                return np.broadcast_to(default, observation.shape)
            value = np.asarray(value)
            if value.dtype != bool or value.shape not in ((count,), observation.shape):
                raise ValueError('expected a boolean row or channel mask')
            return np.broadcast_to(value[:, None] if value.ndim == 1 else value, observation.shape)

        enter, exit, dwell = (parameter(value, channels) for value in (enter, exit, dwell))
        dt = parameter(dt, count)
        if not ((exit < enter).all() and (dwell >= 0).all() and (dt >= 0).all()):
            raise ValueError('expected exit < enter and nonnegative durations')
        if state is None:
            state = DwellState(generation, np.zeros_like(observation, bool), np.zeros_like(observation),
                               np.zeros_like(observation, bool))
        if any(field.shape != observation.shape or field.dtype != dtype
               for field, dtype in zip(state[1:], (bool, np.float32, bool), strict=True)):
            raise ValueError('incompatible dwell state')
        values = (observation, *(np.broadcast_to(value, observation.shape) for value in (enter, exit, dwell)),
                  dt, words(generation), words(state.generation), *state[1:], mask(valid, True), mask(reset, False))
        results = [np.empty_like(source) for source in (generation, *state[1:], state.active)]
        batch = 128 * self.G
        for start in range(0, count, batch):
            indices = np.arange(start, start + batch)
            indices[indices >= count] = 0
            inputs = (np.ascontiguousarray(value[indices], dtype).reshape(shape)
                      for value, dtype, shape in zip(values, self.dtypes, self.shapes, strict=True))
            ids, *outputs = launch(*inputs)
            results[0][start:start + batch] = ids.astype('<u2').view('<u8').reshape(batch)[:count - start]
            for dst, src in zip(results[1:], outputs, strict=True):
                dst[start:start + batch] = src.reshape(batch, channels)[:count - start]
        return DwellResult(DwellState(*results[:4]), results[4])

    def simulate(self, *args, **kwargs):
        return self.advance(self.simulate_batch, *args, **kwargs)


def build(channels, G=1):
    if type(channels) is not int or channels < 1:
        raise ValueError('expected a positive channel count')
    cx = _conv.Context(G)
    types = (np.float32,) * 5 + (np.int32,) * 3 + (np.float32,) + (np.int32,) * 3
    for name, dtype in zip(BINDING.reads, types, strict=True):
        size = (1, 4) if name.endswith('generation') else (1 if name == 'dt' else channels, 1)
        cx.fields[name] = cx.temp(*size, nl.float32 if dtype == np.float32 else nl.int32)
    targets = tuple(tile.slot for tile in emit(cx))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(types) + len(targets)

    @nki.jit
    def kernel(observation, enter, exit, dwell, dt, generation, old_generation, old_active, old_elapsed,
               old_fired, valid, reset):
        args = (observation, enter, exit, dwell, dt, generation, old_generation, old_active, old_elapsed,
                old_fired, valid, reset)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        outputs = tuple(nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs

    return DwellKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:len(types)], types)


def view_dwell_events(observation, enter, exit, dwell, dt, *, generation, state=None, valid=None, reset=None):
    observation = np.asarray(observation)
    if observation.ndim != 2:
        raise ValueError('expected an observation matrix')
    return build(observation.shape[1]).simulate(observation, enter, exit, dwell, dt, generation=generation,
                                               state=state, valid=valid, reset=reset)
