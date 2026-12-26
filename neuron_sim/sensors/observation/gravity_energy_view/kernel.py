"""Per-environment gravity projections with independently gated history commits."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class GravityFrame(NamedTuple):
    xipos: np.ndarray
    gravity: np.ndarray
    origin: np.ndarray
    body_mass: np.ndarray
    valid: np.ndarray


class GravityEnergyView(NamedTuple):
    body_energy: np.ndarray
    group_energy: np.ndarray
    group_delta: np.ndarray
    position_delta: np.ndarray
    gravity_delta: np.ndarray
    origin_delta: np.ndarray
    mass_delta: np.ndarray
    frame: GravityFrame


_CURRENT = GravityFrame._fields[:-1]
_HISTORY = tuple('history_' + name for name in GravityFrame._fields)
_VALUES = GravityEnergyView._fields[:-1]
BINDING = Binding('gravity_energy_view', _CURRENT + _HISTORY + ('members', 'reset', 'valid'), _VALUES + _HISTORY)
_Data = make_data_class(BINDING.reads + _VALUES)


class _GravityKernel(_conv.Kernel):
    def batches(self, data):
        width = 128 * self.G
        for index, batch in enumerate(super().batches(data)):
            remaining = data.nenv - index * width
            if remaining < width:
                batch[-1].reshape(-1)[remaining:] = 0
            yield batch


def _issue(cx, name, dst, left, right):
    cx.ops.append((name, dst.ref(), left.ref(), right.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if name == 'commit':
            mask = _conv._view(slots, right).view(nl.uint32)
            predicate = mask.broadcast(2, dst.shape[2]).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=predicate)
        elif name == 'subtract_rows':
            other = _conv._view(slots, right).broadcast(2, dst.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=nl.subtract, engine=nisa.vector_engine)
        elif name == 'members':
            values = src.permute((0, 1, 3, 2)).broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=values, predicate=_conv._view(slots, right).view(nl.uint32))
        else:
            _conv.execute_ops(slots, (instruction,))


def _project(cx, position, origin, gravity):
    offset = cx.temp(*position.shape)
    if position.shape == origin.shape:
        cx.issue('sub', offset, position, origin)
    else:
        _issue(cx, 'subtract_rows', offset, position, origin)
    cx.issue('mul_rows', offset, offset, gravity)
    result = cx.temp(position.shape[0], 1)
    cx.issue('sum_cols', result, offset)
    cx.release(offset)
    cx.issue('neg', result, result)
    return result


def _group(cx, name, values):
    members = cx.fields['members']
    masked = cx.temp(*members.shape)
    cx.issue('fill', masked, masked, 0.)
    _issue(cx, 'members', masked, values, members)
    total = cx.temp(members.shape[0], 1)
    cx.issue('sum_cols', total, masked)
    cx.fields[name] = total
    cx.release(masked)


def emit(cx):
    fields = cx.fields
    old = []
    for name, history in zip(_CURRENT, _HISTORY[:-1], strict=True):
        current, prior = fields[name], fields[history]
        baseline = cx.binary('copy', current)
        _issue(cx, 'commit', baseline, prior, fields['history_valid'])
        _issue(cx, 'commit', baseline, current, fields['reset'])
        old.append(baseline)
        updated = cx.binary('copy', prior)
        _issue(cx, 'commit', updated, current, fields['valid'])
        fields[history] = updated
    initialized = cx.temp(1, 1, nl.int32)
    cx.issue('copy', initialized, fields['history_valid'])
    _issue(cx, 'commit', initialized, fields['valid'], fields['valid'])
    fields['history_valid'] = initialized

    position, gravity, origin, mass = (fields[name] for name in _CURRENT)
    old_pos, old_gravity, old_origin, old_mass = old
    specific = _project(cx, position, origin, gravity)
    energy = cx.binary('mul', mass, specific)
    fields['body_energy'] = energy
    _group(cx, 'group_energy', energy)
    change = cx.binary('sub', mass, old_mass)
    cx.issue('mul', change, change, specific)
    cx.release(specific)
    _group(cx, 'mass_delta', change)
    cx.release(change)

    previous = _project(cx, old_pos, old_origin, old_gravity)
    cx.issue('mul', previous, previous, old_mass)
    cx.issue('sub', previous, energy, previous)
    _group(cx, 'group_delta', previous)
    cx.release(previous)
    motion = _project(cx, position, old_pos, old_gravity)
    cx.issue('mul', motion, motion, old_mass)
    _group(cx, 'position_delta', motion)
    cx.release(motion)
    shift = _project(cx, old_origin, origin, old_gravity)
    translated = cx.binary('mul_rows', old_mass, shift)
    cx.release(shift)
    _group(cx, 'origin_delta', translated)
    cx.release(translated)
    difference = cx.binary('sub', gravity, old_gravity)
    field = _project(cx, position, origin, difference)
    cx.release(difference)
    cx.issue('mul', field, field, old_mass)
    _group(cx, 'gravity_delta', field)
    for tile in (*old, field):
        cx.release(tile)


def build(m=None, G=1, *, nbody=None, ngroup=1):
    if m is not None:
        return m.cache((__name__, G, ngroup), lambda: build(G=G, nbody=m.nbody, ngroup=ngroup))
    if any(type(size) is not int or size < 1 for size in (nbody, ngroup)):
        raise ValueError('expected positive nbody and ngroup')
    cx = _conv.Context(G)
    frame = ((nbody, 3), (1, 3), (1, 3), (nbody, 1))
    sizes = frame * 2 + ((1, 1), (ngroup, nbody), (1, 1), (1, 1))
    for name, size in zip(BINDING.reads, sizes, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if name in ('history_valid', 'members', 'reset', 'valid')
                                  else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)

    @nki.jit
    def kernel(xipos, gravity, origin, body_mass, history_xipos, history_gravity, history_origin, history_body_mass,
               history_valid, members, reset, valid):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (xipos, gravity, origin, body_mass, history_xipos, history_gravity, history_origin, history_body_mass,
                  history_valid, members, reset, valid)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _GravityKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(sizes)], (np.float32,) * 8 + (np.int32,) * 4)


def prepare(data, body_mass, gravity, origin, members, *, previous=None, reset=None, valid=None):
    """Pack external view inputs for a reusable Kernel; valid gates commits, not measurements."""
    position, mass, gravity, origin, members = map(np.asarray, (data.xipos, body_mass, gravity, origin, members))
    if position.ndim != 3 or position.shape[-1] != 3:
        raise ValueError('expected xipos (E,B,3)')
    nenv, nbody = position.shape[:2]
    if members.ndim != 3 or members.shape[::2] != (nenv, nbody) or members.dtype != np.bool_:
        raise ValueError('expected boolean members (E,groups,B)')
    if mass.shape not in ((nbody,), (nenv, nbody)) or (mass < 0).any():
        raise ValueError('expected nonnegative body_mass (B,) or (E,B)')
    if gravity.shape != (nenv, 3) or origin.shape != gravity.shape:
        raise ValueError('expected gravity and origin (E,3)')
    current = (position, gravity, origin, np.broadcast_to(mass, (nenv, nbody)))
    if any(value.dtype != np.float32 for value in current):
        raise ValueError('expected float32 frame')
    if previous is None:
        previous = GravityFrame(*(np.zeros_like(value) for value in current), np.zeros(nenv, bool))
    history = tuple(getattr(previous, name) for name in _CURRENT)
    if any(value.shape != now.shape or value.dtype != now.dtype for value, now in zip(history, current, strict=True)):
        raise ValueError('incompatible previous frame')
    initialized = getattr(previous, 'valid', np.ones(nenv, bool))
    reset = np.zeros(nenv, bool) if reset is None else np.asarray(reset)
    valid = np.ones(nenv, bool) if valid is None else np.asarray(valid)
    if any(mask.shape != (nenv,) or mask.dtype != np.bool_ for mask in (initialized, reset, valid)):
        raise ValueError('expected boolean row masks (E,)')
    return _Data(nenv, np.float32, *current, *history, initialized, members, reset, valid,
                 np.empty((nenv, nbody), np.float32), *(np.empty(members.shape[:2], np.float32) for _ in _VALUES[1:]))


def gravity_energy_view(data, body_mass, gravity, origin, members, *, previous=None, reset=None, valid=None,
                        kernel=None):
    """Simulate a frame. Pass the returned frame as previous on the next call."""
    state = prepare(data, body_mass, gravity, origin, members, previous=previous, reset=reset, valid=valid)
    if kernel is None:
        kernel = build(nbody=state.xipos.shape[1], ngroup=state.members.shape[1])
    result = kernel.simulate(state)
    frame = GravityFrame(*(getattr(result, name) for name in _HISTORY))
    return GravityEnergyView(*(getattr(result, name) for name in _VALUES), frame)
