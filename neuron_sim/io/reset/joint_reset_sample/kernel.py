"""Indexed scalar joint reset with runtime request slots and transactional readback."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('joint_reset_sample',
                  ('qpos', 'qvel', 'qpos0', 'qvel0', 'pos_range', 'vel_range', 'jnt_limited', 'jnt_range',
                   'pos_unit', 'vel_unit', 'env_ids', 'valid', 'row_id', 'row_count'),
                  ('qpos', 'qvel', 'committed', 'bad_id', 'bad_value'))
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


@dataclass(frozen=True)
class ResetSpec:
    joints: int
    capacity: int


def bind(qpos, qvel, *, qpos0, qvel0, pos_range, vel_range, jnt_limited, jnt_range, pos_unit, vel_unit,
         env_ids=None, valid=None, capacity=None):
    """Pack shared fields and unsorted requests; valid masks request slots, not environment rows."""
    if qpos.ndim != 2 or qpos.dtype != np.float32 or not qpos.size:
        raise ValueError('expected nonempty float32 (E,J) qpos')
    nenv, joints = qpos.shape
    for shape, arrays in ((qpos.shape, (qvel, pos_unit, vel_unit)), ((joints,), (qpos0, qvel0)),
                          ((joints, 2), (pos_range, vel_range, jnt_range))):
        if any(array.shape != shape or array.dtype != np.float32 for array in arrays):
            raise ValueError(f'expected float32 arrays of shape {shape}')
    if jnt_limited.shape != (joints,) or jnt_limited.dtype != bool:
        raise ValueError('expected boolean jnt_limited of shape (J,)')
    rows = np.arange(nenv, dtype=np.int32)
    ids = rows if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in 'iu'):
        raise TypeError('expected one-dimensional integer env_ids')
    active = np.ones(ids.size, bool) if valid is None else np.asarray(valid)
    if active.shape != ids.shape or active.dtype != bool:
        raise ValueError('expected boolean validity per request')
    if capacity is None:
        capacity = max(1, ids.size)
    if capacity < max(1, ids.size):
        raise ValueError('insufficient request capacity')
    requests = np.zeros(capacity, np.int32)
    enabled = np.zeros(capacity, bool)
    if ids.dtype.itemsize > 4 or ids.dtype == np.uint32:
        ids = ids.clip(0 if ids.dtype.kind == 'u' else -2147483648, 2147483647)
    requests[:ids.size] = ids
    enabled[:ids.size] = active

    def shared(array):
        return np.broadcast_to(array, (nenv, *array.shape))

    flags = [np.zeros(nenv, bool) for _ in range(3)]
    data = _Data(nenv, np.float32, qpos, qvel, shared(qpos0), shared(qvel0), shared(pos_range.T),
                 shared(vel_range.T), shared(jnt_limited), shared(jnt_range.T), pos_unit, vel_unit,
                 shared(requests), shared(enabled), rows, np.full(nenv, nenv, np.int32), *flags)
    return ResetSpec(joints, capacity), data


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'finite':
            nisa.activation(dst=dst, op=nl.is_finite, data=src)
        elif kind == 'commit':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=mask)
        elif kind in ('equal', 'below', 'ordered', 'min', 'max'):
            rhs = _conv._view(slots, right)
            if kind in ('equal', 'below'):
                rhs = rhs.broadcast(3, dst.shape[3])
            if kind == 'ordered':
                op = nl.less_equal
            elif kind in ('equal', 'below'):
                op = nl.equal if kind == 'equal' else nl.less
            else:
                op = nl.minimum if kind == 'min' else nl.maximum
            nisa.tensor_tensor(dst=dst, data1=src, data2=rhs, op=op, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx):
    """Update the resident state tiles and emit per-row status for whole-call validation."""
    fields = cx.fields

    def custom(kind, left, right=None, dst=None):
        if dst is None:
            dst = cx.temp(*left.shape)
        cx.ops.append((kind, dst.ref(), left.ref(), None if right is None else right.ref()))
        cx.instructions['Scalar' if kind == 'finite' else 'Vector'] += 1
        return dst

    ids, valid = fields['env_ids'], fields['valid']
    matches = custom('equal', ids, fields['row_id'])
    cx.issue('mul', matches, matches, valid)
    count = cx.temp(1, 1)
    cx.issue('sum_cols', count, matches)
    cx.issue('ge', fields['committed'], count, 1.)
    cx.release(matches)
    in_range = custom('below', ids, fields['row_count'])
    nonnegative = cx.binary('ge', ids, 0.)
    cx.issue('mul', in_range, in_range, nonnegative)
    cx.release(nonnegative)
    ok = cx.select(valid, in_range, 1.)
    cx.issue('min_cols', count, ok)
    cx.issue('lt', fields['bad_id'], count, 1.)
    for tile in (count, in_range, ok):
        cx.release(tile)

    good = cx.temp(*fields['qpos'].shape)
    cx.issue('fill', good, good, 1.)

    def require(condition):
        cx.issue('mul', good, good, condition)
        cx.release(condition)

    def ordered(low, high):
        require(custom('finite', low))
        require(custom('finite', high))
        require(custom('ordered', low, high))

    for name, interval, sample in (('qpos', 'pos_range', 'pos_unit'), ('qvel', 'vel_range', 'vel_unit')):
        bounds = fields[interval]
        start = fields[name + '0']
        left, right = bounds.rows(0, 1), bounds.rows(1, 1)
        ordered(left, right)
        low, high = cx.binary('add', start, left), cx.binary('add', start, right)
        require(custom('finite', low))
        require(custom('finite', high))
        if name == 'qpos':
            limits = fields['jnt_range']
            lower = cx.select(fields['jnt_limited'], limits.rows(0, 1), low)
            upper = cx.select(fields['jnt_limited'], limits.rows(1, 1), high)
            ordered(lower, upper)
            custom('max', low, lower, low)
            custom('min', high, upper, high)
            cx.release(lower)
            cx.release(upper)
            require(custom('ordered', low, high))
        unit = cx.temp(*good.shape)
        cx.issue('fill', unit, unit, 0.)
        custom('commit', fields[sample], fields['committed'], unit)
        require(custom('finite', unit))
        require(cx.binary('ge', unit, 0.))
        require(cx.binary('le', unit, 1.))
        weighted = cx.binary('scale', unit, -1.)
        cx.issue('offset', weighted, weighted, 1.)
        cx.issue('mul', weighted, weighted, low)
        cx.issue('mul', unit, unit, high)
        cx.issue('add', weighted, weighted, unit)
        custom('max', weighted, low, weighted)
        custom('min', weighted, high, weighted)
        custom('commit', weighted, fields['committed'], fields[name])
        for tile in (low, high, unit, weighted):
            cx.release(tile)
    success = cx.temp(1, 1)
    cx.issue('min_cols', success, good)
    cx.issue('lt', fields['bad_value'], success, 1.)
    cx.release(success)
    cx.release(good)


def build(m: ResetSpec, G=1) -> _conv.Kernel:
    if m.joints < 1 or m.capacity < 1:
        raise ValueError('expected positive joint and request dimensions')
    cx = _conv.Context(G)
    scalars = ('row_id', 'row_count', 'committed', 'bad_id', 'bad_value')
    integer = ('jnt_limited', 'env_ids', 'valid', *scalars)
    for name in BINDING.reads + BINDING.writes[2:]:
        rows = 2 if name.endswith('_range') else 1
        width = m.capacity if name in ('env_ids', 'valid') else 1 if name in scalars else m.joints
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name in integer else nl.float32)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, qpos0, qvel0, pos_range, vel_range, jnt_limited, jnt_range, pos_unit, vel_unit,
               env_ids, valid, row_id, row_count):
        inputs = (qpos, qvel, qpos0, qvel0, pos_range, vel_range, jnt_limited, jnt_range, pos_unit, vel_unit,
                  env_ids, valid, row_id, row_count)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    types = tuple(np.int32 if name in integer else np.float32 for name in BINDING.reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(types)], types)


def unpack(data):
    if data.bad_id.any():
        raise IndexError('env_ids out of range')
    if data.bad_value.any():
        raise ValueError('invalid reset interval or selected sample')
    return data.qpos, data.qvel, data.committed


def joint_reset_sample(qpos, qvel, **kwargs):
    spec, data = bind(qpos, qvel, **kwargs)
    return unpack(build(spec).simulate(data))
