"""Grouped world loads, transported to runtime origins and optional local frames."""

from dataclasses import dataclass, field

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('group_wrench_view', ('body_id', 'force', 'point', 'torque', 'groups', 'ref_pos', 'ref_mat'),
                  ('wrench',))
_Data = make_data_class(BINDING.reads + BINDING.writes)


@dataclass(frozen=True)
class ViewSpec:
    sources: int
    groups: int
    bodies: int
    local: bool
    _cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    def cache(self, key, factory):
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]


def bind(body_id, force, point, torque, groups, ref_pos, *, ref_mat=None, source_id=None):
    """Pack the float32 group-wrench inputs; labels never participate in dispatch."""
    if body_id.ndim != 2 or body_id.dtype.kind not in 'iu':
        raise ValueError('expected integer body_id (E,N)')
    if source_id is not None and (source_id.shape != body_id.shape or source_id.dtype.kind not in 'iu'):
        raise ValueError('expected integer source_id (E,N)')
    if groups.ndim != 2 or groups.dtype != np.bool_:
        raise ValueError('expected boolean groups (groups,bodies)')
    nenv, count = body_id.shape
    size, bodies = groups.shape
    for value in (force, point, torque):
        if value.shape != (nenv, count, 3) or value.dtype != np.float32:
            raise ValueError('expected float32 loads (E,N,3)')
    if ref_pos.shape != (nenv, size, 3) or ref_pos.dtype != np.float32:
        raise ValueError('expected float32 reference points')
    if ref_mat is not None and (ref_mat.shape != (nenv, size, 3, 3) or ref_mat.dtype != np.float32):
        raise ValueError('expected float32 local-to-world rotations')
    if body_id.dtype.itemsize > 4 or body_id.dtype == np.uint32:
        body_id = body_id.clip(0 if body_id.dtype.kind == 'u' else -2147483648, 2147483647)
    if not count:
        body_id = np.full((nenv, 1), -1, np.int32)
        force = point = torque = np.zeros((nenv, 1, 3), np.float32)
    if not bodies:
        groups = np.zeros((size, 1), bool)
    spec = ViewSpec(max(count, 1), size, max(bodies, 1), ref_mat is not None)
    if ref_mat is None:
        ref_mat = np.empty((nenv, 0), np.float32)
    table = np.broadcast_to(groups, (nenv, *groups.shape))
    return spec, _Data(nenv, np.float32, body_id, force, point, torque, table, ref_pos, ref_mat,
                       np.empty((nenv, size, 6), np.float32))


def group_wrench_view(body_id, force, point, torque, groups, ref_pos, *, ref_mat=None, source_id=None):
    spec, data = bind(body_id, force, point, torque, groups, ref_pos, ref_mat=ref_mat, source_id=source_id)
    if not spec.groups:
        return data.wrench
    return _conv.run_segment(spec, data, BINDING.segment)[0].wrench


def _vector(cx, code, dst, src, operand=None):
    cx.ops.append((code, dst.ref(), src.ref(), operand))
    cx.instructions['Vector'] += 1


def emit(cx, model, constants=None):
    """Form all group masks in one pass over body numbers, then reuse load scratch."""
    fields = cx.fields
    count = model.sources
    masks = cx.temp(count, model.groups)
    cx.issue('fill', masks, masks, 0.)
    match = cx.temp(count, 1)
    for body in range(model.bodies):
        _vector(cx, 'equal', match, fields['body_id'], body)
        for group in range(model.groups):
            member = fields['groups'].rows(group, 1).cols(body)
            term = cx.binary('mul_rows', match, member)
            cx.issue('add', masks.cols(group), masks.cols(group), term)
            cx.release(term)
    cx.release(match)
    result = fields['wrench']
    predicate = cx.temp(count, 3)
    for group in range(model.groups):
        _vector(cx, 'expand', predicate, masks.cols(group))
        origin = fields['ref_pos'].rows(group, 1)
        shift = cx.temp(count, 3)
        _vector(cx, 'shift', shift, fields['point'], origin.ref())
        arm = cx.select(predicate, shift, 0.)
        cx.release(shift)
        force = cx.select(predicate, fields['force'], 0.)
        torque = cx.select(predicate, fields['torque'], 0.)
        moment = _math.emit_cross(cx, arm, force)
        cx.issue('add', moment, torque, moment)
        for offset, vector in ((0, force), (3, moment)):
            for axis in range(3):
                _vector(cx, 'total', result.rows(group, 1).cols(offset + axis), vector.cols(axis))
        for tile in (force, arm, torque, moment):
            cx.release(tile)
    cx.release(predicate)
    cx.release(masks)
    if model.local:
        for offset in (0, 3):
            target = result.cols(offset, 3)
            local = _math.emit_mat_t_vec(cx, fields['ref_mat'], target)
            cx.issue('copy', target, local)
            cx.release(local)


def _execute(slots, ops):
    for instruction in ops:
        code, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if code == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif code == 'expand':
            nisa.tensor_copy(dst=dst, src=src.broadcast(3, 3), engine=nisa.vector_engine)
        elif code == 'shift':
            origin = _conv._view(slots, right).broadcast(2, src.shape[2])
            nisa.tensor_tensor(dst=dst, data1=src, data2=origin, op=nl.subtract, engine=nisa.vector_engine)
        elif code == 'total':
            nisa.tensor_reduce(dst=dst, data=src, axis=(2, 3), op=nl.add, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def build(m: ViewSpec, G=1) -> _conv.Kernel:
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, lanes):
    cx = _conv.Context(lanes)
    count, size = model.sources, model.groups
    reads = BINDING.reads if model.local else BINDING.reads[:-1]
    dims = ((count, 1), (count, 3), (count, 3), (count, 3), (size, model.bodies), (size, 3), (size, 9))
    for name, shape in zip(reads, dims[:len(reads)], strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in ('body_id', 'groups') else nl.float32)
    output = cx.fields['wrench'] = cx.temp(size, 6)
    cx.instructions['DMA'] = len(reads) + 1
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_slot = output.slot

    @nki.jit
    def kernel(body_id, force, point, torque, groups, ref_pos, ref_mat=None):
        slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, types, strict=True)]
        args = (body_id, force, point, torque, groups, ref_pos, ref_mat)
        for index in range(output_slot):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _execute(slots, ops)
        out = nl.ndarray(shapes[output_slot], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[output_slot])
        return out

    dtypes = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in types[:output_slot])
    return _conv.Kernel(BINDING.segment, reads, BINDING.writes, lanes, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:output_slot], dtypes)
