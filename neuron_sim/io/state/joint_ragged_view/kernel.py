"""Per-environment joint slots: snapshot first, then commit both fields atomically."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, JointType, Model, make_data_class

BINDING = Binding('joint_ragged_view',
                  ('qpos', 'qvel', 'joint_ids', 'qpos_restore', 'qvel_restore', 'qpos_mask', 'qvel_mask'),
                  ('qpos', 'qvel', 'qpos_view', 'qvel_view', 'qpos_valid', 'qvel_valid',
                   'qpos_adr', 'qvel_adr', 'conflict'))
_Batch = make_data_class(BINDING.reads + BINDING.writes[2:])
_FIELDS = (('qpos', 7), ('qvel', 6))


def bind(data, joint_ids, *, qpos_restore=None, qvel_restore=None, qpos_mask=False, qvel_mask=False):
    """Pack (environment, slot) IDs. Out-of-range IDs are inert; masks default to read only."""
    ids = np.asarray(joint_ids)
    if ids.ndim != 2 or ids.shape[0] != data.nenv or not ids.shape[1] or ids.dtype.kind not in 'iu':
        raise ValueError('expected integer joint_ids of shape (nenv, capacity)')
    if ids.size and (ids.min() < -2147483648 or ids.max() > 2147483647):
        raise ValueError('joint IDs must fit int32')
    fields = dict(joint_ids=ids.astype(np.int32), conflict=np.zeros(data.nenv, bool))
    for (name, width), values, mask in zip(_FIELDS, (qpos_restore, qvel_restore), (qpos_mask, qvel_mask), strict=True):
        state = getattr(data, name)
        if data.dtype != np.float32 or state.dtype != np.float32 or state.ndim != 2 or state.shape[0] != data.nenv:
            raise ValueError('expected float32 state matrices')
        shape = (*ids.shape, width)
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape not in ((), ids.shape, shape):
            raise ValueError('expected boolean field, slot or component mask')
        if values is None:
            if mask.any():
                raise ValueError('missing restore values')
            values = np.zeros(shape, np.float32)
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError('expected float32 restore components')
        fields[name] = state
        fields[name + '_restore'] = values
        fields[name + '_mask'] = np.broadcast_to(mask[..., None] if mask.ndim == 2 else mask, shape)
        fields[name + '_view'] = np.empty(shape, np.float32)
        fields[name + '_valid'] = np.empty(shape, bool)
        fields[name + '_adr'] = np.empty(shape, np.int32)
    return _Batch(data.nenv, data.dtype, **fields)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        dst = _conv._view(slots, dest)
        src = _conv._view(slots, left)
        if kind == 'match':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif kind == 'select':
            predicate = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            nisa.tensor_copy_predicated(dst=dst, src=src, predicate=predicate)
        elif kind == 'enable':
            predicate = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=predicate, op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, model):
    """Accumulate write multiplicities by physical column, including aliased joints."""
    fields = cx.fields

    def vector(kind, dst, src, operand):
        cx.ops.append((kind, dst.ref(), src.ref(), operand if isinstance(operand, int) else operand.ref()))
        cx.instructions['Vector'] += 1

    totals = []
    staged = {}
    for name, maximum in _FIELDS:
        state = fields[name]
        counts = cx.temp(*state.shape)
        staged[name] = cx.binary('copy', state)
        for tile, initial in ((counts, 0.), (fields[name + '_view'], 0.), (fields[name + '_adr'], -1)):
            cx.issue('fill', tile, tile, initial)
        starts = model.jnt_qposadr if name == 'qpos' else model.jnt_dofadr
        for joint in range(model.njnt):
            kind = JointType(model.jnt_type[joint])
            width = maximum if kind == JointType.FREE else maximum - 3 if kind == JointType.BALL else 1
            start = int(starts[joint])
            source = state.cols(start, width)
            columns = cx.temp(1, width, nl.int32)
            for offset in range(width):
                column = columns.cols(offset)
                cx.issue('fill', column, column, start + offset)
            match = cx.temp(1, 1)
            enabled = cx.temp(1, width)
            for slot in range(fields['joint_ids'].shape[0]):
                vector('match', match, fields['joint_ids'].rows(slot, 1), joint)
                view, adr, mask, values = (fields[name + suffix].rows(slot, 1).cols(0, width)
                                           for suffix in ('_view', '_adr', '_mask', '_restore'))
                vector('select', view, source, match)
                vector('select', adr, columns, match)
                vector('enable', enabled, mask, match)
                hits = counts.cols(start, width)
                cx.issue('add', hits, hits, enabled)
                cx.issue('copy_if', staged[name].cols(start, width), values, enabled)
            for tile in (columns, match, enabled):
                cx.release(tile)
        cx.issue('ge', fields[name + '_valid'], fields[name + '_adr'], 0)
        cx.issue('ge', counts, counts, 2.)
        totals.append(cx.temp(1, 1))
        cx.issue('sum_cols', totals[-1], counts)
        cx.release(counts)
    cx.issue('add', totals[0], *totals)
    cx.issue('ge', fields['conflict'], totals[0], 1.)
    for name, candidate in staged.items():
        vector('select', candidate, fields[name], fields['conflict'])
        fields[name] = candidate
    for total in totals:
        cx.release(total)


def build(m: Model, G=1, *, capacity=3) -> _conv.Kernel:
    if type(capacity) is not int or capacity < 1 or min(m.nq, m.nv) < 1:
        raise ValueError('expected positive slot capacity and state widths')
    for table in (m.jnt_type, m.jnt_qposadr, m.jnt_dofadr):
        if table.shape != (m.njnt,) or table.dtype.kind not in 'iu':
            raise ValueError('invalid joint table')
    return m.cache((__name__, G, capacity), lambda: _build(m, G, capacity))


def _build(model, group, capacity):
    cx = _conv.Context(group)
    sizes = dict(qpos=(1, model.nq), qvel=(1, model.nv), joint_ids=(capacity, 1), conflict=(1, 1))
    for name in BINDING.reads + BINDING.writes[2:]:
        size = sizes.get(name, (capacity, 7 if name.startswith('qpos') else 6))
        integer = name in ('joint_ids', 'conflict') or name.endswith(('_mask', '_valid', '_adr'))
        cx.fields[name] = cx.temp(*size, nl.int32 if integer else nl.float32)
    emit(cx, model)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    inputs = len(BINDING.reads)
    cx.instructions['DMA'] = inputs + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, joint_ids, qpos_restore, qvel_restore, qpos_mask, qvel_mask):
        args = (qpos, qvel, joint_ids, qpos_restore, qvel_restore, qpos_mask, qvel_mask)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(inputs):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        result = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return tuple(result)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:inputs])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:inputs], types)
