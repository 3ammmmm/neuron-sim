"""Standalone float32 joint power and work ledger on resident NKI tiles."""

from collections import namedtuple
from functools import lru_cache
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import Binding

JointWork = namedtuple('JointWork', 'positive negative net')
LedgerResult = namedtuple('LedgerResult', 'power state final final_valid')
_DATA = ('qvel', 'qfrc_actuator', 'qfrc_passive', 'qfrc_applied', 'xfrc_applied', 'xipos', 'subtree_com', 'cdof')
_MASKS = ('valid', 'done', 'reset', 'final_valid')
BINDING = Binding('joint_work_ledger',
                  (*_DATA, 'body_rootid', 'body_dof_mask', 'jnt_dofadr', 'dt', 'valid', 'done', 'reset',
                   'old_positive', 'old_negative', 'old_net'),
                  ('power', 'positive', 'negative', 'net', 'final_positive', 'final_negative', 'final_net',
                   'final_valid'))


def _applied(cx, bodies, nv):
    fields = cx.fields
    cdof = fields['cdof']
    angular = cdof.cols(0, 3)
    ones = cx.binary('fill', angular, 1.)
    force, torque = (cx.binary('fill', fields['qvel'], 0.) for _ in range(2))
    for body in range(1, bodies):
        root = fields['body_rootid'].rows(body, 1)
        center = cx.binary('copy', fields['subtree_com'].rows(0, 1))
        for index in range(1, body + 1):
            reached = cx.binary('ge', root, float(index))
            for axis in range(3):
                cx.issue('copy_if', center.cols(axis), fields['subtree_com'].rows(index, 1).cols(axis), reached)
            cx.release(reached)
        cx.issue('sub', center, fields['xipos'].rows(body, 1), center)
        offset = cx.binary('mul_rows', ones, center)
        cx.release(center)
        linear = emit_cross(cx, angular, offset)
        cx.release(offset)
        cx.issue('add', linear, linear, cdof.cols(3, 3))
        mask = fields['body_dof_mask'].rows(body * nv, nv)
        for total, direction, start in ((force, linear, 0), (torque, angular, 3)):
            wrench = cx.binary('mul_rows', ones, fields['xfrc_applied'].rows(body, 1).cols(start, 3))
            term = emit_dot3(cx, direction, wrench)
            cx.release(wrench)
            cx.issue('add', term, total, term)
            cx.issue('copy_if', total, term, mask)
            cx.release(term)
        cx.release(linear)
    cx.release(ones)
    cx.issue('add', force, force, torque)
    cx.release(torque)
    cx.issue('add', force, force, fields['qfrc_applied'])
    return force


def _power(cx, bodies, nv, joints, valid):
    fields = cx.fields
    applied = _applied(cx, bodies, nv)
    products = cx.temp(nv, 3)
    for channel, force in enumerate((fields['qfrc_actuator'], fields['qfrc_passive'], applied)):
        cx.issue('mul', products.cols(channel), fields['qvel'], force)
    cx.release(applied)
    power = fields['power']
    cx.issue('fill', power, power, 0.)
    ones = cx.binary('fill', power.cols(0, 3), 1.)
    for dof in range(nv):
        started = cx.binary('le', fields['jnt_dofadr'], float(dof))
        selected = cx.binary('copy', started)
        if joints > 1:
            cx.issue('sub', selected.rows(0, joints - 1), started.rows(0, joints - 1), started.rows(1, joints - 1))
        cx.release(started)
        cx.issue('mul', selected, selected, valid)
        candidate = cx.binary('mul_rows', ones, products.rows(dof, 1))
        cx.issue('add', candidate, power.cols(0, 3), candidate)
        for channel in range(3):
            cx.issue('copy_if', power.cols(channel), candidate.cols(channel), selected)
        cx.release(candidate)
        cx.release(selected)
    cx.release(ones)
    cx.release(products)
    cx.issue('add', power.cols(3), power.cols(0), power.cols(1))
    cx.issue('add', power.cols(3), power.cols(3), power.cols(2))


def _channels(cx, column):
    result = cx.temp(column.shape[0], 4)
    for index in range(4):
        cx.issue('copy', result.cols(index), column)
    return result


def emit(cx, model, constants=()):
    """Select half-open DoF intervals before splitting work by sign."""
    bodies, nv, joints = model
    fields = cx.fields
    ones = cx.temp(joints, 1)
    cx.issue('fill', ones, ones, 1.)
    valid = cx.binary('mul_rows', ones, fields['valid'])
    _power(cx, bodies, nv, joints, valid)
    finished = fields['final_valid']
    cx.issue('mul', finished, fields['valid'], fields['done'])
    snapshot_col = cx.binary('mul_rows', ones, finished)
    clear_col = cx.binary('mul_rows', ones, fields['reset'])
    cx.issue('copy_if', clear_col, ones, snapshot_col)
    snapshot, clear, active = (_channels(cx, column) for column in (snapshot_col, clear_col, valid))
    for tile in (ones, valid, snapshot_col, clear_col):
        cx.release(tile)
    step = _channels(cx, fields['dt'])
    delta = cx.binary('mul_rows', fields['power'], step)
    cx.release(step)
    zero = cx.binary('fill', delta, 0.)
    for name in JointWork._fields:
        old = fields['old_' + name]
        state = fields[name]
        final = fields['final_' + name]
        increment = cx.binary('copy', delta)
        if name != 'net':
            exclude = cx.binary('greater', zero, delta) if name == 'positive' else cx.binary('greater', delta, zero)
            cx.issue('copy_if', increment, zero, exclude)
            cx.release(exclude)
        cx.issue('add', increment, old, increment)
        cx.issue('copy', state, old)
        cx.issue('copy_if', state, increment, active)
        cx.release(increment)
        cx.issue('copy', final, zero)
        cx.issue('copy_if', final, state, snapshot)
        cx.issue('copy_if', state, zero, clear)
    for tile in (active, snapshot, clear, delta, zero):
        cx.release(tile)


@lru_cache(maxsize=32)
def _build(bodies, nv, joints, group):
    cx = _conv.Context(group)
    layout = {name: (nv, 1) for name in _DATA[:4]}
    layout.update(xfrc_applied=(bodies, 6), xipos=(bodies, 3), subtree_com=(bodies, 3), cdof=(nv, 6),
                  body_rootid=(bodies, 1), body_dof_mask=(bodies * nv, 1), jnt_dofadr=(joints, 1), dt=(1, 1))
    layout.update(dict.fromkeys(_MASKS, (1, 1)))
    for name in (*BINDING.reads, *BINDING.writes):
        integer = name in (*_MASKS, 'body_rootid', 'body_dof_mask', 'jnt_dofadr')
        cx.fields[name] = cx.temp(*layout.get(name, (joints, 4)), nl.int32 if integer else nl.float32)
    emit(cx, (bodies, nv, joints))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(BINDING.reads)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += count + len(outputs)

    @nki.jit
    def step(velocity, actuator, passive, applied, wrench, position, com, cdof, roots, mask, starts,
             dt, valid, done, reset, positive, negative, net):
        inputs = (velocity, actuator, passive, applied, wrench, position, com, cdof, roots, mask, starts,
                  dt, valid, done, reset, positive, negative, net)
        tiles = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        result = []
        for index in outputs:
            dest = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=tiles[index])
            result.append(dest)
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        step, shapes[:count], types)


def build(m, G=1):
    return _build(m.nbody, m.nv, m.njnt, G)


def joint_work_ledger(model, data, dt, *, state=None, valid=None, done=None, reset_ids=(), G=1):
    """Run one frame, forwarding result.state to the next invocation."""
    if data.dtype != np.float32:
        raise TypeError('joint_work_ledger requires float32 Data')
    size = data.nenv
    shape = (size, model.njnt, 4)
    valid = np.ones(size, bool) if valid is None else np.asarray(valid)
    done = np.zeros(size, bool) if done is None else np.asarray(done)
    if any(mask.shape != (size,) or mask.dtype != bool for mask in (valid, done)):
        raise ValueError('valid and done must be boolean vectors per environment')
    ids = np.asarray(reset_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise ValueError('reset_ids must be an integer sequence')
    if (ids < 0).any() or (ids >= size).any():
        raise IndexError('reset_ids outside batch')
    reset = np.zeros(size, bool)
    reset[ids.astype(int)] = True
    step = np.asarray(dt, np.float32)
    if step.shape not in ((), (size,)):
        raise ValueError('dt must be scalar or per environment')
    step = np.broadcast_to(step, (size,))
    if not np.isfinite(step[valid]).all() or (step[valid] < 0).any():
        raise ValueError('valid dt must be finite and nonnegative')
    if state is None:
        state = JointWork(*(np.zeros(shape, np.float32) for _ in range(3)))
    if len(state) != 3 or any(field.shape != shape or field.dtype != np.float32 for field in state):
        raise ValueError('state must match batch, joint count and precision')
    kernel = build(model, G)
    routing = (model.body_rootid, body_dof_mask(model), model.jnt_dofadr)
    tables = (np.broadcast_to(table, (size, *table.shape)) for table in routing)
    inputs = (*(getattr(data, name) for name in _DATA), *tables, step, valid, done, reset, *state)
    frame = SimpleNamespace(nenv=size, **dict(zip(kernel.reads, inputs, strict=True)))
    batches = [kernel.simulate_batch(*args) for args in kernel.batches(frame)]

    def unpack(index):
        target, dtype = ((size,), bool) if kernel.writes[index] == 'final_valid' else (shape, np.float32)
        if not batches:
            return np.empty(target, dtype)
        values = np.concatenate([batch[index] for batch in batches]).reshape(-1, *target[1:])
        return values[:size].astype(dtype, copy=False)

    return LedgerResult(unpack(0), JointWork(*map(unpack, range(1, 4))), JointWork(*map(unpack, range(4, 7))),
                        unpack(7))


run = joint_work_ledger
