"""Runtime body selection and moving-frame snapshots on Trainium."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('relative_body_view',
                  ('xpos', 'xquat', 'world_linvel', 'world_angvel', 'reference_ids', 'target_ids'),
                  ('pos', 'quat', 'linvel', 'angvel', 'valid'))
_Data = make_data_class(BINDING.reads + BINDING.writes)
_WIDTHS = (3, 4, 3, 3)


class ViewSpec(NamedTuple):
    nbody: int
    nslot: int


class RelativeBodyView(NamedTuple):
    pos: np.ndarray
    quat: np.ndarray
    linvel: np.ndarray
    angvel: np.ndarray
    valid: np.ndarray


def bind(xpos, xquat, linvel, angvel, reference_ids, target_ids):
    states = tuple(map(np.asarray, (xpos, xquat, linvel, angvel)))
    if states[0].ndim != 3:
        raise ValueError('expected state shape (E, B, width)')
    nenv, nbody = states[0].shape[:2]
    for state, width in zip(states, _WIDTHS, strict=True):
        if state.shape != (nenv, nbody, width) or state.dtype != np.float32:
            raise ValueError('invalid body state shape or dtype; expected float32')
    refs, targets = np.asarray(reference_ids), np.asarray(target_ids)
    if refs.shape != (nenv,) or targets.ndim != 2 or targets.shape[0] != nenv:
        raise ValueError('expected reference_ids (E,) and target_ids (E, S)')
    for ids in (refs, targets):
        if ids.dtype.kind not in 'iu':
            raise ValueError('body IDs must be integers')
        if ids.size and (ids.min() < -1 or ids.max() >= nbody):
            raise IndexError('body ID outside [-1, B)')
    if not nbody:
        states = tuple(np.zeros((nenv, 1, width), np.float32) for width in _WIDTHS)
    outputs = tuple(np.empty((*targets.shape, width), np.float32) for width in _WIDTHS)
    data = _Data(nenv, np.float32, *states, refs, targets, *outputs, np.empty(targets.shape, bool))
    return ViewSpec(max(1, nbody), targets.shape[1]), data


def _broadcast(cx, source, rows):
    result = cx.temp(rows, source.shape[1])
    cx.ops.append(('broadcast', result.ref(), source.ref(), None))
    cx.instructions['Vector'] += 1
    return result


def _gather(cx, ids, width, tables):
    base = cx.binary('scale', ids, float(width))
    indices = cx.temp(ids.shape[0], width, nl.uint32)
    for col in range(width):
        cx.issue('offset', indices.cols(col), base, float(col))
    cx.release(base)
    for table in tables:
        result = cx.temp(*indices.shape)
        cx.ops.append(('gather', result.ref(), table.ref(), indices.ref()))
        cx.instructions['GpSimd'] += cx.G
        yield result
    cx.release(indices)


def _execute(slots, ops):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'gather':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left)
            indices = _conv._view(slots, right)
            for group in range(dst.shape[1]):
                nisa.nc_n_gather(dst=dst[:, group, :, :], data=src[:, group, 0, :], indices=indices[:, group, :, :])
        elif kind == 'broadcast':
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, left).broadcast(2, dst.shape[2])
            nisa.tensor_copy(dst=dst, src=src, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, model):
    fields = cx.fields
    count = model.nslot
    ids = cx.temp(count + 1, 1)
    cx.issue('copy', ids.rows(0, 1), fields['reference_ids'])
    cx.issue('copy', ids.rows(1, count), fields['target_ids'])
    present = cx.binary('ge', ids, 0.)
    valid = present.rows(1, count)
    cx.issue('copy', fields['valid'], valid)
    refs = _broadcast(cx, ids.rows(0, 1), count)
    world = cx.binary('lt', refs, 0.)
    delta = cx.binary('sub', ids.rows(1, count), refs)
    cx.issue('mul', delta, delta, delta)
    different = cx.binary('ge', delta, 1.)
    cx.issue('mul', different, different, valid)
    cx.release(delta)
    cx.release(refs)
    cx.issue('mul', ids, ids, present)
    position, linear, angular = _gather(cx, ids, 3, (fields['xpos'], fields['world_linvel'], fields['world_angvel']))
    rotation, = _gather(cx, ids, 4, (fields['xquat'],))
    cx.release(ids)

    def relative(table):
        base = _broadcast(cx, table.rows(0, 1), count)
        result = cx.binary('sub', table.rows(1, count), base)
        cx.release(base)
        return result

    def store(name, local, table):
        output = fields[name]
        cx.issue('fill', output, output, 0.)
        if name == 'quat':
            cx.issue('fill', output.cols(0), output.cols(0), 1.)
        for col in range(output.shape[1]):
            cx.issue('copy_if', local.cols(col), table.rows(1, count).cols(col), world)
            cx.issue('copy_if', output.cols(col), local.cols(col), different)
        cx.release(local)
        cx.release(table)

    base_quat = _broadcast(cx, rotation.rows(0, 1), count)
    inverse = _math.emit_quat_inv(cx, base_quat)
    cx.release(base_quat)
    store('quat', _math.emit_quat_mul(cx, inverse, rotation.rows(1, count)), rotation)
    offset = relative(position)
    spin = _broadcast(cx, angular.rows(0, 1), count)
    transport = _math.emit_cross(cx, spin, offset)
    velocity = relative(linear)
    cx.issue('sub', velocity, velocity, transport)
    relative_spin = cx.binary('sub', angular.rows(1, count), spin)
    for tile in (spin, transport):
        cx.release(tile)
    for name, vector, source in (('pos', offset, position), ('linvel', velocity, linear),
                                 ('angvel', relative_spin, angular)):
        store(name, _math.emit_rotate(cx, vector, inverse), source)
        cx.release(vector)
    for tile in (inverse, world, different, present):
        cx.release(tile)


def build(m: ViewSpec, G=1):
    if min(m) < 1:
        raise ValueError('expected nonempty physical body and slot dimensions')
    cx = _conv.Context(G)
    sizes = [(1, m.nbody * width) for width in _WIDTHS] + [(1, 1), (m.nslot, 1)]
    sizes.extend((m.nslot, width) for width in (*_WIDTHS, 1))
    for name, shape in zip(BINDING.reads + BINDING.writes, sizes, strict=True):
        dtype = nl.int32 if name in ('reference_ids', 'target_ids', 'valid') else nl.float32
        cx.fields[name] = cx.temp(*shape, dtype)
    emit(cx, m)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(sizes)

    @nki.jit
    def kernel(xpos, xquat, world_linvel, world_angvel, reference_ids, target_ids):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        inputs = (xpos, xquat, world_linvel, world_angvel, reference_ids, target_ids)
        for index in range(6):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in range(6, 11)]
        for index in range(5):
            nisa.dma_copy(dst=outputs[index], src=slots[6 + index])
        return outputs[0], outputs[1], outputs[2], outputs[3], outputs[4]

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:6], (np.float32,) * 4 + (np.int32,) * 2)


def relative_body_view(xpos, xquat, linvel, angvel, reference_ids, target_ids):
    spec, data = bind(xpos, xquat, linvel, angvel, reference_ids, target_ids)
    result = build(spec).simulate(data) if spec.nslot else data
    return RelativeBodyView(*(getattr(result, name) for name in BINDING.writes))
