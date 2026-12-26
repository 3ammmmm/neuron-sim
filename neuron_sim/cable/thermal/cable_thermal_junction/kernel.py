"""Implicit heat exchange on a batched, dynamically wired cable network."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, make_data_class


class CableThermalJunction(NamedTuple):
    temperature: np.ndarray
    junction_temperature: np.ndarray
    branch_heat: np.ndarray
    node_heat: np.ndarray
    junction_heat: np.ndarray
    external_heat: np.ndarray


BINDING = Binding('cable_thermal_junction', (
    'temperature', 'junction_temperature', 'branches', 'node_capacity', 'junction_capacity',
    'resistance', 'dt', 'connected', 'fixed'), CableThermalJunction._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[2:])


def _subtract_product(cx, dst, vector, scalar):
    product = cx.binary('mul_rows', vector, scalar)
    cx.issue('sub', dst, dst, product)
    cx.release(product)


def _solve(cx, columns, rhs):
    """Eliminate the SPD branch system in place, retaining the upper triangle."""
    count = len(columns)
    inverses = []
    for pivot, column in enumerate(columns):
        inverse = emit_recip(cx, column.rows(pivot, 1))
        inverses.append(inverse)
        remaining = count - pivot - 1
        if remaining:
            factors = cx.binary('mul_rows', column.rows(pivot + 1, remaining), inverse)
            for target in (*columns[pivot + 1:], rhs):
                _subtract_product(cx, target.rows(pivot + 1, remaining), factors, target.rows(pivot, 1))
            cx.release(factors)
    for pivot in reversed(range(count)):
        solution = rhs.rows(pivot, 1)
        cx.issue('mul', solution, solution, inverses[pivot])
        if pivot:
            _subtract_product(cx, rhs.rows(0, pivot), columns[pivot].rows(0, pivot), solution)
        cx.release(inverses[pivot])
        cx.release(columns[pivot])


def _assemble(cx, columns, rhs, active, side, temperature, inverse, anchored):
    """Add each endpoint's incidence outer product divided by its capacity."""
    indices = cx.fields['branches'].cols(side)
    masks = []
    for index in range(temperature.shape[0]):
        mask = cx.binary('ge', indices, index)
        upper = cx.binary('le', indices, index)
        cx.issue('mul', mask, mask, upper)
        cx.release(upper)
        cx.issue('mul', mask, mask, active)
        masks.append(mask)
        contribution = cx.binary('mul_rows', mask, temperature.rows(index, 1))
        cx.issue('sub' if side else 'add', rhs, rhs, contribution)
        cx.release(contribution)
        if not side:
            fixed = cx.binary('ge', cx.fields['fixed'].rows(index, 1), 1)
            reservoir = cx.binary('mul_rows', mask, fixed)
            cx.issue('add', anchored, anchored, reservoir)
            cx.issue('sub', mask, mask, reservoir)
            cx.release(fixed)
            cx.release(reservoir)
        weighted = cx.binary('mul_rows', mask, inverse.rows(index, 1))
        for branch, column in enumerate(columns):
            term = cx.binary('mul_rows', weighted, mask.rows(branch, 1))
            cx.issue('add', column, column, term)
            cx.release(term)
        cx.release(weighted)
    return masks


def _commit(cx, masks, heat, temperature, inverse, op):
    stored = cx.binary('fill', temperature, 0.)
    for index, mask in enumerate(masks):
        total = stored.rows(index, 1)
        cx.issue('mul', mask, mask, heat)
        for branch in range(heat.shape[0]):
            cx.issue(op, total, total, mask.rows(branch, 1))
        cx.release(mask)
    change = cx.binary('mul', stored, inverse)
    cx.release(inverse)
    cx.issue('add', change, temperature, change)
    nonzero = cx.binary('mask_bits', stored, 0x7fffffff)
    updated = cx.select(nonzero, change, temperature)
    cx.release(nonzero)
    cx.release(change)
    return updated, stored


def emit(cx):
    fields = cx.fields
    nodes, junctions = fields['temperature'], fields['junction_temperature']
    resistance = fields['resistance']
    count = resistance.shape[0]
    finite = cx.binary('lt', resistance, float('inf'))
    active = cx.select(fields['connected'], finite, 0.)
    cx.release(finite)
    inverse_node = emit_recip(cx, fields['node_capacity'])
    inverse_junction = emit_recip(cx, fields['junction_capacity'])
    heat = cx.binary('fill', resistance, 0.)
    anchored = cx.binary('fill', resistance, 0.)
    columns = [cx.binary('fill', resistance, 0.) for _ in range(count)]
    node_masks = _assemble(cx, columns, heat, active, 0, nodes, inverse_node, anchored)
    junction_masks = _assemble(cx, columns, heat, active, 1, junctions, inverse_junction, anchored)
    rate = emit_recip(cx, fields['dt'])
    diagonal = cx.binary('mul_rows', resistance, rate)
    cx.release(rate)
    safe = cx.select(active, diagonal, 1.)
    cx.release(diagonal)
    for index, column in enumerate(columns):
        pivot = column.rows(index, 1)
        cx.issue('add', pivot, pivot, safe.rows(index, 1))
    cx.release(safe)
    _solve(cx, columns, heat)
    fields['branch_heat'] = cx.select(active, heat, 0.)
    cx.release(heat)
    cx.release(active)
    heat = fields['branch_heat']
    fields['external_heat'] = cx.select(anchored, heat, 0.)
    cx.release(anchored)
    fields['temperature'], fields['node_heat'] = _commit(cx, node_masks, heat, nodes, inverse_node, 'sub')
    fields['junction_temperature'], fields['junction_heat'] = _commit(
        cx, junction_masks, heat, junctions, inverse_junction, 'add')


def build(nnode, njunction, nbranch, G=1):
    """Only sizes are static; even the pairs can change between launches."""
    cx = _conv.Context(G)
    sizes = (nnode, njunction, nbranch, nnode, njunction, nbranch, 1, nbranch, nnode)
    inputs = BINDING.reads if nbranch else tuple(name for name, size in zip(BINDING.reads[:2], sizes[:2], strict=True)
                                                if size)
    for name, size in zip(BINDING.reads, sizes, strict=True):
        if name not in inputs:
            continue
        dtype = nl.int32 if name in ('branches', 'connected', 'fixed') else nl.float32
        cx.fields[name] = cx.temp(size, 2 if name == 'branches' else 1, dtype)
    if nbranch:
        emit(cx)
        writes = BINDING.writes
    else:
        for name, ledger in (('temperature', 'node_heat'), ('junction_temperature', 'junction_heat')):
            if name in inputs:
                cx.fields[ledger] = cx.binary('fill', cx.fields[name], 0.)
        writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(temperature, junction_temperature, branches, node_capacity, junction_capacity,
               resistance, dt, connected, fixed):
        return launch((temperature, junction_temperature, branches, node_capacity, junction_capacity,
                       resistance, dt, connected, fixed))

    @nki.jit
    def isolated(temperature, junction_temperature):
        return launch((temperature, junction_temperature))

    @nki.jit
    def single_side(state):
        return launch((state,))

    @nki.jit
    def empty():
        return launch(())

    function = kernel if nbranch else (empty, single_side, isolated)[len(inputs)]
    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        function, shapes[:len(inputs)], types, inputs, writes)


def pack(temperature, junction_temperature, branches, node_capacity, junction_capacity,
         resistance, dt, connected=True, fixed=False):
    """Validate and broadcast thermal junction inputs without evaluating heat exchange."""
    if temperature.ndim != 2 or junction_temperature.ndim != 2 or len(temperature) != len(junction_temperature):
        raise ValueError('expected batched node and junction temperatures')
    for state in (temperature, junction_temperature):
        if state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('expected finite float32 temperatures')
    nenv, nnode = temperature.shape
    branches = np.asarray(branches)
    if branches.ndim not in (2, 3) or branches.shape[-1] != 2 or branches.dtype.kind not in 'iu':
        raise ValueError('expected integer (node, junction) pairs')
    shape = (nenv, branches.shape[-2])
    pairs = np.broadcast_to(branches, (*shape, 2))
    if pairs.size and (pairs.min() < 0 or pairs[..., 0].max() >= nnode
                       or pairs[..., 1].max() >= junction_temperature.shape[1]):
        raise ValueError('branch index out of range')
    connected = np.broadcast_to(connected, shape)
    fixed = np.broadcast_to(fixed, temperature.shape)
    if connected.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')

    def positive(value, target, allow_inf=False):
        array = np.broadcast_to(np.asarray(value, np.float32), target)
        if not (array > 0).all() or (not allow_inf and not np.isfinite(array).all()):
            raise ValueError('expected positive parameters; only resistance may be infinite')
        return array

    return _Data(nenv, temperature.dtype, temperature, junction_temperature, pairs,
                 positive(node_capacity, temperature.shape), positive(junction_capacity, junction_temperature.shape),
                 positive(resistance, shape, True), positive(dt, (nenv, 1)), connected, fixed,
                 np.empty(shape, np.float32), np.empty_like(temperature), np.empty_like(junction_temperature),
                 np.empty(shape, np.float32))


def run(temperature, junction_temperature, branches, node_capacity, junction_capacity,
        resistance, dt, connected=True, fixed=False):
    data = pack(temperature, junction_temperature, branches, node_capacity, junction_capacity,
                resistance, dt, connected, fixed)
    kernel = build(temperature.shape[1], junction_temperature.shape[1], data.branches.shape[1])
    result = kernel.simulate(data)
    return CableThermalJunction(*(getattr(result, name) for name in BINDING.writes))
