"""Environment-local history claims, without applying or rescaling any load."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.coupling.exchange.coupling_history_reset.static import BINDING, EMPTY, CableHistory, ParticleHistory, PbdHistory, Result


class Spec(NamedTuple):
    cable: bool
    before: int
    count: int
    words: int
    reals: int


def _words(array):
    if array.dtype.kind not in 'iu':
        raise TypeError('expected integer identity')
    return array.astype('<u8', order='C').view('<i4').reshape(*array.shape, 2)


def _pack(history, nenv, *, previous=False):
    cable = isinstance(history, CableHistory)
    values = history.history_impulse if cable else history.multiplier
    if values.ndim != 3:
        raise ValueError('expected batched xyz history')
    count = values.shape[1]
    shape = (nenv, count)
    if values.shape != (*shape, 3) or values.dtype != np.float32:
        raise ValueError('expected float32 xyz history with matching environment shape')
    if cable:
        ids = history.history_id
        integers = (ids, history.target_cable, history.rigid_id, history.target_node)
        reals = (history.coordinate,)
        valid = np.ones(shape, bool)
        if (any(field.shape != shape for field in (*integers, *reals)) or history.committed.shape != (nenv,)
                or history.committed.dtype.kind != 'i' or ids.dtype.kind != 'i'
                or (ids < -1).any() or (history.committed < -1).any()):
            raise ValueError('invalid cable ledger shape or identity')
        live = ids >= 0
        if ((history.target_cable[live] < 0).any() or (history.rigid_id[live] < 0).any()
                or (history.target_node[live] < -1).any()
                or not np.isfinite(history.coordinate[live & (history.target_node == -1)]).all()):
            raise ValueError('invalid cable target')
    else:
        valid = live = history.valid
        if (valid.shape != shape or valid.dtype != np.bool_ or history.compliance.shape != shape
                or not history.node_id.ndim):
            raise ValueError('invalid history shape or mask')
        width = history.node_id.shape[-1]
        if not width or history.weights.shape != (*shape, width):
            raise ValueError('invalid weight shape')
        reals = (history.compliance, history.weights)
        if isinstance(history, PbdHistory):
            if (history.link_id.shape != (count,) or history.rigid_id.shape != (count,)
                    or history.generation.shape != shape or history.node_id.shape != (count, width)
                    or history.local_anchor.shape != (*shape, 3)):
                raise ValueError('invalid PBD topology shape')
            ids = np.broadcast_to(history.link_id, shape)
            integers = (ids, history.generation, np.broadcast_to(history.rigid_id, shape),
                        np.broadcast_to(history.node_id, (*shape, width)))
            reals += (history.local_anchor,)
            if any((field < 0).any() for field in integers):
                raise ValueError('invalid PBD identity')
            if previous and not all(np.isfinite(field[valid]).all() for field in (*reals, values)):
                raise ValueError('invalid previous PBD record')
            live = np.ones(shape, bool)
        else:
            ids = history.constraint_id
            integers = (ids, history.target_id, history.node_id)
            if (ids.shape != shape or history.target_id.shape != shape or history.node_id.shape != (*shape, width)
                    or np.ndim(history.timestep) or not np.isfinite(history.timestep) or history.timestep <= 0):
                raise ValueError('invalid particle history')
    if any(field.dtype != np.float32 for field in reals):
        raise ValueError('expected float32 history')
    for row, enabled in zip(ids, live, strict=True):
        active = row[enabled]
        if len(set(active)) != len(active):
            raise ValueError('duplicate active identity')

    def columns(field):
        return field[..., None] if field.ndim == 2 else field

    keys = np.concatenate([_words(field).reshape(*shape, field.shape[2] * 2)
                           for field in map(columns, integers)], axis=2)
    real = np.concatenate([columns(field) for field in reals], axis=2)
    return keys, real, valid[..., None], values


def bind(selected, previous, current):
    if selected.ndim != 1 or selected.dtype != np.bool_:
        raise ValueError('expected an environment selection mask')
    if not isinstance(current, (CableHistory, ParticleHistory, PbdHistory)):
        raise TypeError('unknown coupling history')
    nenv = len(selected)
    keys, real, valid, _ = _pack(current, nenv)
    cable = isinstance(current, CableHistory)
    if type(previous) is not type(current):
        previous = None
    old = _pack(previous, nenv, previous=True) if previous is not None else None
    if old is None or not old[0].shape[1] or old[0].shape[2] != keys.shape[2]:
        old = tuple(np.zeros((nenv, 1, width), dtype) for width, dtype in
                    ((keys.shape[2], np.int32), (real.shape[2], np.float32), (1, bool), (3, np.float32)))
    control = selected.astype(np.int32)[:, None]
    if cable:
        stamp = previous.committed if previous is not None else np.full_like(current.committed, -1)
        control = np.concatenate((control, _words(stamp)), axis=1)
    count = keys.shape[1]
    if not count:
        keys, real, valid = (np.zeros((nenv, 1, field.shape[2]), field.dtype) for field in (keys, real, valid))
    spec = Spec(cable, old[0].shape[1], keys.shape[1], keys.shape[2], real.shape[2])
    data = SimpleNamespace(nenv=nenv, control=control, keys=keys, real=real, valid=valid, old_keys=old[0],
                           old_real=old[1], old_valid=old[2], payload=old[3], current=current, previous=previous,
                           count=count)
    return spec, data


def _execute(slots, ops):
    for op, dest, left, right in ops:
        if op in ('xor', 'equal', 'move'):
            dst = _conv._view(slots, dest)
            source = _conv._view(slots, left)
            other = _conv._view(slots, right)
            if op == 'move':
                if source.shape[2] != dst.shape[2]:
                    source = source.broadcast(2, dst.shape[2])
                if other.shape[2] != dst.shape[2]:
                    other = other.broadcast(2, dst.shape[2])
                nisa.tensor_copy_predicated(dst=dst, src=source, predicate=other.view(nl.uint32))
            else:
                nisa.tensor_tensor(dst=dst, data1=source, data2=other.broadcast(2, dst.shape[2]),
                                   op=nl.bitwise_xor if op == 'xor' else nl.equal, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, ((op, dest, left, right),))


def emit(cx, spec):
    fields = cx.fields
    count = spec.count

    def vector(op, dst, left, right):
        cx.ops.append((op, dst.ref(), left.ref(), right.ref()))
        cx.instructions['Vector'] += 1

    def filled(width, value, dtype=nl.int32, rows=count):
        tile = cx.temp(rows, width, dtype)
        cx.issue('fill', tile, tile, value)
        return tile

    reset = fields['control'].cols(0)
    zero, one = filled(1, 0), filled(1, 1)
    slots, values, valid = filled(1, -1), filled(3, 0., nl.float32), filled(1, 0)
    allowed = cx.temp(count, 1, nl.int32)
    cx.issue('copy', allowed, fields['valid'])
    vector('move', allowed, zero, reset)
    if spec.cable:
        stamp = fields['control'].cols(1, 2)
        absent = filled(2, -1, rows=1)
        for col in range(2):
            cx.issue('copy_if', stamp.cols(col), absent.cols(col), reset)
        identity = filled(2, -1)

        def present(start):
            difference = cx.temp(count, 2, nl.int32)
            vector('xor', difference, fields['keys'].cols(start, 2), absent)
            result = filled(1, 0)
            for col in range(2):
                cx.issue('copy_if', result, one, difference.cols(col))
            return result

        active, node = present(0), present(6)
        cx.issue('mul', allowed, allowed, active)
    mismatch = cx.temp(count, spec.words, nl.int32)
    equal = cx.temp(count, spec.reals, nl.int32)
    match, index = filled(1, 0), filled(1, 0)
    for old in range(spec.before):
        cx.issue('copy', match, zero)
        vector('move', match, allowed, fields['old_valid'].rows(old, 1))
        vector('xor', mismatch, fields['keys'], fields['old_keys'].rows(old, 1))
        for col in range(spec.words):
            cx.issue('copy_if', match, zero, mismatch.cols(col))
        vector('equal', equal, fields['real'], fields['old_real'].rows(old, 1))
        if spec.cable:
            cx.issue('copy_if', equal, one, node)
        for col in range(spec.reals):
            cx.issue('mul', match, match, equal.cols(col))
        cx.issue('fill', index, index, old)
        cx.issue('copy_if', slots, index, match)
        cx.issue('copy_if', valid, one, match)
        for axis in range(3):
            vector('move', values.cols(axis), fields['payload'].rows(old, 1).cols(axis), match)
    if spec.cable:
        for col in range(2):
            cx.issue('copy_if', identity.cols(col), fields['keys'].cols(col), valid)
        return slots, values, identity, stamp
    return slots, values, valid


def build(m, G=1):
    cx = _conv.Context(G)
    inputs = dict(control=(1, 3 if m.cable else 1), keys=(m.count, m.words), real=(m.count, m.reals),
                  valid=(m.count, 1), old_keys=(m.before, m.words), old_real=(m.before, m.reals),
                  old_valid=(m.before, 1), payload=(m.before, 3))
    types = []
    for name, shape in inputs.items():
        floating = name in ('real', 'old_real', 'payload')
        types.append(np.float32 if floating else np.int32)
        cx.fields[name] = cx.temp(*shape, nl.float32 if floating else nl.int32)
    outputs = tuple(tile.ref() for tile in emit(cx, m))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(control, keys, real, valid, old_keys, old_real, old_valid, payload):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((control, keys, real, valid, old_keys, old_real, old_valid, payload)):
            nisa.dma_copy(dst=slots[index], src=source)
        _execute(slots, ops)
        results = []
        for ref in outputs:
            source = _conv._view(slots, ref)
            result = nl.ndarray(source.shape, dtypes[ref[0]], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=source)
            results.append(result)
        return tuple(results)

    writes = ('claimed_slot', 'values') + (('history_id', 'committed') if m.cable else ('valid',))
    return _conv.Kernel(BINDING.segment, tuple(inputs), writes, G, cx.instructions, cx.peak, kernel,
                        shapes[:len(inputs)], tuple(types))


def execute(kernel, data, launch):
    batches = [launch(kernel, *args) for args in kernel.batches(data)]
    rows = [np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:data.nenv]
            for parts in zip(*batches, strict=True)]
    current, count = data.current, data.count
    if not batches:
        rows = [np.empty((0, count, 1), np.int32), np.empty((0, count, 3), np.float32),
                np.empty((0, count, 2 if isinstance(current, CableHistory) else 1), np.int32),
                np.empty((0, 1, 2), np.int32)]
    claimed = rows[0][:, :count, 0].astype(int)
    values = rows[1][:, :count].copy()
    if isinstance(current, CableHistory):
        ids = rows[2][:, :count].view('<i8')[..., 0].astype(current.history_id.dtype)
        stamp = rows[3].view('<i8')[:, 0, 0].astype(current.committed.dtype)
        history = CableHistory(stamp, ids, values, *(field.copy() for field in current[3:]))
    else:
        fields = {name: value.copy() for name, value in current._asdict().items()
                  if name not in ('multiplier', 'valid', 'timestep')}
        if isinstance(current, ParticleHistory):
            fields['timestep'] = (current if data.previous is None else data.previous).timestep
        history = type(current)(**fields, multiplier=values, valid=rows[2][:, :count, 0].astype(bool))
    return Result(history, claimed)


def run(selected, previous, current):
    if current is EMPTY:
        if selected.ndim != 1 or selected.dtype != np.bool_:
            raise ValueError('expected an environment selection mask')
        return Result(EMPTY, EMPTY)
    spec, data = bind(selected, previous, current)
    return execute(build(spec), data, _conv.Kernel.simulate_batch)
