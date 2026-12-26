"""Standalone float32 task selection and overlapping DoF velocity reductions."""

from functools import lru_cache
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

BINDING = Binding('task_velocity_view',
                  ('jacp', 'jacr', 'qvel', 'task_ids', 'group_mask', 'active', 'old_groups', 'old_total', 'old_rest'),
                  ('groups', 'total', 'remainder', 'bad'))
_Frame = make_data_class(BINDING.reads + ('groups',))
_INTEGER = ('task_ids', 'group_mask', 'active')


class TaskVelocityView(NamedTuple):
    groups: np.ndarray
    total: np.ndarray
    remainder: np.ndarray
    bad: np.ndarray


def bind(jacp, jacr, qvel, task_ids, group_mask, *, active=None, previous=None):
    """Return (static extents, frame); empty axes have one physical padding slot."""
    jacp, jacr, qvel, task_ids, group_mask = map(np.asarray, (jacp, jacr, qvel, task_ids, group_mask))
    if qvel.ndim != 2 or jacp.ndim != 4 or any(arr.dtype != np.float32 for arr in (jacp, jacr, qvel)):
        raise ValueError('expected float32 Jacobians and qvel')
    nenv, nv = qvel.shape
    tasks = jacp.shape[1]
    if jacp.shape != (nenv, tasks, nv, 3) or jacr.shape != jacp.shape:
        raise ValueError('expected Jacobians (E,T,V,3)')
    if task_ids.shape != (nenv,) or task_ids.dtype.kind not in 'iu':
        raise ValueError('expected integer task_ids (E,)')
    if task_ids.dtype.itemsize > 4 or (task_ids.dtype.kind == 'u' and task_ids.dtype.itemsize == 4):
        task_ids = task_ids.clip(0 if task_ids.dtype.kind == 'u' else -(2**31), 2**31 - 1)
    if group_mask.ndim == 2:
        group_mask = np.broadcast_to(group_mask, (nenv, *group_mask.shape))
    if group_mask.ndim != 3 or group_mask.shape[::2] != (nenv, nv) or group_mask.dtype != bool:
        raise ValueError('expected boolean mask (G,V) or (E,G,V)')
    active = np.ones(nenv, bool) if active is None else np.asarray(active)
    if active.shape != (nenv,) or active.dtype != bool:
        raise ValueError('expected boolean active (E,)')
    groups = group_mask.shape[1]
    shapes = ((nenv, groups, 6), (nenv, 6), (nenv, 6))
    old = tuple(np.zeros(shape, np.float32) for shape in shapes) if previous is None else previous[:3]
    for value, shape in zip(old, shapes, strict=True):
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError('expected matching float32 previous velocities')

    def padded(array):
        if 0 not in array.shape[1:]:
            return array
        return np.zeros((nenv, *(max(1, size) for size in array.shape[1:])), array.dtype)

    return (tasks, nv, groups), _Frame(nenv, np.float32, padded(jacp), padded(jacr), padded(qvel), task_ids,
                                       padded(group_mask), active, padded(old[0]), old[1], old[2], old[0])


def _broadcast(cx, op, dest, source, column):
    cx.ops.append((op, dest.ref(), source.ref(), column.ref()))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        op, dest, source, column = instruction
        if op in ('put', 'weight'):
            dst = _conv._view(slots, dest)
            src = _conv._view(slots, source)
            rhs = _conv._view(slots, column)
            if rhs.shape[2] != dst.shape[2]:
                rhs = rhs.broadcast(2, dst.shape[2])
            if op == 'put':
                nisa.tensor_copy_predicated(dst=dst, src=src, predicate=rhs.view(nl.uint32).broadcast(3, dst.shape[3]))
            else:
                nisa.tensor_tensor(dst=dst, data1=src, data2=rhs.broadcast(3, dst.shape[3]),
                                   op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, spec):
    """Return three velocity tiles and an int32 bad bit per environment."""
    tasks, nv, groups = spec
    width, count = max(1, nv), max(1, groups)
    fields = cx.fields
    ids = fields['task_ids']
    valid = cx.binary('ge', ids, 0)
    below = cx.binary('lt', ids, tasks)
    cx.issue('mul', valid, valid, below)
    cx.release(below)
    terms = cx.temp(width, 6)
    halves = ((0, 'jacp'), (3, 'jacr'))
    for offset, name in halves:
        cx.issue('copy', terms.cols(offset, 3), fields[name].rows(0, width))
    for task in range(1, tasks):
        select = cx.binary('ge', ids, task)
        for offset, name in halves:
            source = fields[name].rows(task * width, width)
            _broadcast(cx, 'put', terms.cols(offset, 3), source, select)
        cx.release(select)
    _broadcast(cx, 'weight', terms, terms, fields['qvel'])

    def reduce_rows(values, dest):
        cx.issue('copy', dest, values.rows(0, 1))
        for dof in range(1, width):
            cx.issue('add', dest, dest, values.rows(dof, 1))

    sums = cx.temp(count + 2, 6)
    reduce_rows(terms, sums.rows(count, 1))
    covered = cx.temp(width, 1)
    selected = cx.temp(width, 6)
    cx.issue('fill', covered, covered, 0.)
    for group in range(count):
        mask = fields['group_mask'].rows(group * width, width)
        cx.issue('add', covered, covered, mask)
        cx.issue('fill', selected, selected, 0.)
        _broadcast(cx, 'put', selected, terms, mask)
        reduce_rows(selected, sums.rows(group, 1))
    cx.issue('lt', covered, covered, 1.)
    cx.issue('fill', selected, selected, 0.)
    _broadcast(cx, 'put', selected, terms, covered)
    reduce_rows(selected, sums.rows(count + 1, 1))
    for tile in (selected, terms, covered):
        cx.release(tile)

    exponent = cx.binary('mask_bits', sums, 0x7f800000)
    cx.issue('lt', exponent, exponent, float('inf'))
    finite = cx.temp(count + 2, 1)
    cx.issue('min_cols', finite, exponent)
    cx.release(exponent)
    for row in range(count + 2):
        cx.issue('mul', valid, valid, finite.rows(row, 1))
    cx.release(finite)
    cx.issue('mul', valid, valid, fields['active'])
    bad = cx.temp(1, 1, nl.int32)
    cx.issue('sub', bad, fields['active'], valid)
    outputs = []
    for name, start, length in (('old_groups', 0, count), ('old_total', count, 1), ('old_rest', count + 1, 1)):
        result = cx.binary('copy', fields[name])
        _broadcast(cx, 'put', result, sums.rows(start, length), valid)
        outputs.append(result)
    cx.release(sums)
    cx.release(valid)
    return *outputs, bad


class ViewKernel(_conv.Kernel):
    def run(self, frame, launch):
        batches = [launch(*batch) for batch in self.batches(frame)]
        if not batches:
            return TaskVelocityView(frame.groups.copy(), frame.old_total.copy(), frame.old_rest.copy(),
                                    np.zeros(0, bool))
        groups, total, rest, bad = (np.concatenate(parts).reshape(-1, *parts[0].shape[2:])[:frame.nenv]
                                    for parts in zip(*batches, strict=True))
        return TaskVelocityView(groups[:, :frame.groups.shape[1]], total[:, 0], rest[:, 0], bad[:, 0, 0].astype(bool))

    def simulate(self, frame):
        return self.run(frame, self.simulate_batch)


@lru_cache(maxsize=32)
def build(m, G=1):
    tasks, width, count = (max(1, size) for size in m)
    cx = _conv.Context(G)
    layout = ((tasks * width, 3), (tasks * width, 3), (width, 1), (1, 1), (count * width, 1),
              (1, 1), (count, 6), (1, 6), (1, 6))
    for name, shape in zip(BINDING.reads, layout, strict=True):
        cx.fields[name] = cx.temp(*shape, nl.int32 if name in _INTEGER else nl.float32)
    targets = tuple(tile.slot for tile in emit(cx, m))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(jacp, jacr, qvel, task_ids, group_mask, active, old_groups, old_total, old_rest):
        inputs = (jacp, jacr, qvel, task_ids, group_mask, active, old_groups, old_total, old_rest)
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _execute(slots, ops)
        outputs = tuple(nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm) for index in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs

    cx.instructions['DMA'] = len(layout) + len(targets)
    return ViewKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                      kernel, shapes[:len(layout)], tuple(np.int32 if name in _INTEGER else np.float32
                                                        for name in BINDING.reads))


def task_velocity_view(*args, **kwargs):
    spec, frame = bind(*args, **kwargs)
    return build(spec).simulate(frame)
