"""Stable source-wise constraint records and untruncated J-transpose forces."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding


class ConstraintRowView(NamedTuple):
    row: np.ndarray
    efc_force: np.ndarray
    contribution: np.ndarray
    qfrc_constraint: np.ndarray
    count: np.ndarray
    overflow: np.ndarray


BINDING = Binding('constraint_row_view', ('efc_type', 'efc_id', 'nefc', 'efc_force', 'efc_J', 'sources', 'efc_active'),
                  ConstraintRowView._fields)


@dataclass(kw_only=True)
class RowKernel(_conv.Kernel):
    dimensions: tuple


def _issue(cx, op, dst, src, operand):
    cx.ops.append((op, dst.ref(), src.ref(), operand.ref() if isinstance(operand, _conv.Tile) else operand))
    cx.instructions['Vector'] += 1


def _execute(slots, ops):
    for instruction in ops:
        op, dest, left, right = instruction
        dst, src = _conv._view(slots, dest), _conv._view(slots, left)
        if op == 'equal':
            nisa.tensor_scalar(dst=dst, data=src, op0=nl.equal, operand0=right, engine=nisa.vector_engine)
        elif op in ('xor', 'gate'):
            other = _conv._view(slots, right).broadcast(2, dst.shape[2])
            func = nl.bitwise_xor if op == 'xor' else nl.multiply
            nisa.tensor_tensor(dst=dst, data1=src, data2=other, op=func, engine=nisa.vector_engine)
        elif op == 'select':
            mask = _conv._view(slots, right).view(nl.uint32).broadcast(3, dst.shape[3])
            data = src if src.shape[2] == dst.shape[2] else src.broadcast(2, dst.shape[2])
            nisa.tensor_copy_predicated(dst=dst, src=data, predicate=mask)
        elif op == 'project':
            force = _conv._view(slots, right).broadcast(3, dst.shape[3])
            nisa.tensor_tensor(dst=dst, data1=src, data2=force, op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(slots, (instruction,))


def emit(cx, types, ids, nefc, force, jac, sources, active, width, capacity):
    """Scan physical rows once, carrying an independent rank for every query lane."""
    queries, dofs = sources.shape[0], jac.shape[1]
    slots = max(1, capacity)
    rows = cx.temp(queries, slots, nl.int32)
    values = cx.temp(queries, slots)
    terms = cx.temp(queries, slots * dofs)
    total = cx.temp(queries, dofs)
    count = cx.temp(queries, 1, nl.int32)
    overflow = cx.temp(queries, 1, nl.int32)
    cx.issue('fill', rows, rows, -1)
    for tile in (values, terms, total, count):
        cx.issue('fill', tile, tile, 0)

    diff = cx.temp(queries, 1, nl.int32)
    match, keep, selected = (cx.temp(queries, 1) for _ in range(3))
    valid = cx.temp(1, 1)
    index = cx.temp(1, 1, nl.int32)
    product = cx.temp(queries, dofs)
    for slot in range(width):
        cx.issue('ge', valid, nefc, slot + 1)
        cx.issue('mul', valid, valid, active.rows(slot, 1))
        for col, field, mask in ((0, types, match), (1, ids, keep)):
            _issue(cx, 'xor', diff, sources.cols(col), field.rows(slot, 1))
            _issue(cx, 'equal', mask, diff, 0)
        cx.issue('mul', match, match, keep)
        _issue(cx, 'gate', match, match, valid)
        cx.issue('fill', selected, selected, 0)
        cx.issue('fill', product, product, 0)
        _issue(cx, 'select', selected, force.rows(slot, 1), match)
        _issue(cx, 'select', product, jac.rows(slot, 1), match)
        _issue(cx, 'project', product, product, selected)
        cx.issue('add', total, total, product)
        cx.issue('fill', index, index, slot)
        for rank in range(min(slot + 1, capacity)):
            _issue(cx, 'equal', keep, count, rank)
            cx.issue('mul', keep, keep, match)
            _issue(cx, 'select', rows.cols(rank), index, keep)
            cx.issue('copy_if', values.cols(rank), selected, keep)
            _issue(cx, 'select', terms.cols(rank * dofs, dofs), product, keep)
        cx.issue('add', count, count, match)
    cx.issue('ge', overflow, count, capacity + 1)
    for tile in (diff, match, keep, selected, valid, index, product):
        cx.release(tile)
    return rows, values, terms, total, count, overflow


def build(m=None, G=1, *, width, nv, queries, capacity):
    if m is not None:
        return m.cache((__name__, G, width, nv, queries, capacity),
                       lambda: build(G=G, width=width, nv=nv, queries=queries, capacity=capacity))
    if min(width, nv, queries, capacity) < 0:
        raise ValueError('negative row view dimension')
    cx = _conv.Context(G)
    size = max(1, width)
    inputs = (cx.temp(size, 1, nl.int32), cx.temp(size, 1, nl.int32), cx.temp(1, 1, nl.int32),
              cx.temp(size, 1), cx.temp(size, max(1, nv)), cx.temp(max(1, queries), 2, nl.int32),
              cx.temp(size, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, width, capacity))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(types, ids, nefc, force, jac, sources, active):
        slots = [nl.ndarray(shape, dtype=dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((types, ids, nefc, force, jac, sources, active)):
            nisa.dma_copy(dst=slots[num], src=field)
        _execute(slots, ops)
        results = []
        for num in outputs:
            result = nl.ndarray(shapes[num], dtype=dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[num])
            results.append(result)
        return tuple(results)

    host_types = (np.int32, np.int32, np.int32, np.float32, np.float32, np.int32, np.int32)
    return RowKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes, kernel,
                     shapes[:len(inputs)], host_types, dimensions=(width, nv, queries, capacity))


def constraint_row_view(efc_type, efc_id, nefc, efc_force, efc_J, sources, capacity, *, efc_active=None, G=1,
                        program=None):
    """Run a float32 view; an optional build result can be reused across source identities and batches."""
    if isinstance(capacity, bool) or not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError('expected nonnegative integer capacity')
    capacity = int(capacity)
    nenv, width, nv = efc_J.shape
    shape = (nenv, width)
    if any(field.shape != shape for field in (efc_type, efc_id, efc_force)):
        raise ValueError('inconsistent row shapes')
    if efc_force.dtype != np.float32 or efc_J.dtype != np.float32:
        raise ValueError('expected float32 forces and Jacobian')
    nefc = np.asarray(nefc)
    if nefc.shape != (nenv,) or nefc.dtype.kind not in 'iu' or (nefc < 0).any() or (nefc > width).any():
        raise ValueError('invalid row extent')
    if efc_active is None:
        efc_active = np.ones(shape, bool)
    if efc_active.shape != shape or efc_active.dtype != np.bool_:
        raise ValueError('expected boolean row mask')
    sources = np.asarray(sources)
    if sources.shape == (0,):
        sources = np.empty((0, 2), np.int32)
    if sources.ndim == 2:
        sources = np.broadcast_to(sources, (nenv, *sources.shape))
    if sources.ndim != 3 or sources.shape[::2] != (nenv, 2):
        raise ValueError('expected shared or per-environment source pairs')
    for field in (efc_type, efc_id, sources):
        if field.dtype.kind not in 'iu' or (field < -2**31).any() or (field >= 2**31).any():
            raise ValueError('expected int32-compatible identities')
    queries = sources.shape[1]
    dimensions = (width, nv, queries, capacity)
    if program is None:
        program = build(G=G, width=width, nv=nv, queries=queries, capacity=capacity)
    elif program.dimensions != dimensions or program.G != G:
        raise ValueError('incompatible row view program')

    def physical(field):
        return field if field.size else np.zeros(tuple(max(1, axis) for axis in field.shape), field.dtype)

    data = SimpleNamespace(nenv=nenv, efc_type=physical(efc_type), efc_id=physical(efc_id), nefc=nefc,
                           efc_force=physical(efc_force), efc_J=physical(efc_J), sources=physical(sources),
                           efc_active=physical(efc_active))
    base = (nenv, queries)
    records = (*base, capacity)
    result = ConstraintRowView(np.empty(records, np.int32), np.empty(records, np.float32),
                               np.empty((*records, nv), np.float32), np.empty((*base, nv), np.float32),
                               np.empty(base, np.int32), np.empty(base, bool))
    batch = 128 * G
    for number, args in enumerate(program.batches(data)):
        start = number * batch
        for dest, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = dest[start:start + batch]
            if chunk.size:
                chunk[:] = output.reshape(batch, *dest.shape[1:])[:len(chunk)]
    return result
