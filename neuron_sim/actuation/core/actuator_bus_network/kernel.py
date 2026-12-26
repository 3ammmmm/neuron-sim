"""Runtime-indexed resistive networks, one independent circuit per lane."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.chol import kernel as _chol
from neuron_sim.runtime import conv as _conv
from neuron_sim.solver.pgs.pgs_scalar import _vector_recip
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('actuator_bus_network',
                  ('source_node', 'source_voltage', 'line_nodes', 'line_resistance', 'actuator_node',
                   'back_emf', 'actuator_resistance', 'current_limit', 'line_enabled'),
                  ('connected', 'node_voltage', 'actuator_voltage', 'actuator_current', 'actuator_power',
                   'line_current', 'line_loss', 'source_current', 'source_power', 'regen_power'))


def _indicators(cx, indices, size):
    result = cx.temp(indices.shape[0], size)
    for node in range(size):
        lower = cx.binary('ge', indices, node)
        upper = cx.binary('le', indices, node)
        cx.issue('mul', result.cols(node), lower, upper)
        cx.release(lower)
        cx.release(upper)
    return result


def _scale_rows(cx, matrix, factors):
    rows, width = matrix.shape
    result = cx.temp(rows, width)
    _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, result, rows, width, width, 1),
                  _chol._pattern(cx, matrix, rows, width, cx.shapes[matrix.slot][-1], 1),
                  _chol._pattern(cx, factors, rows, width, cx.shapes[factors.slot][-1], 0))
    return result


def _product(cx, left, right, *, transpose=False):
    """Matrix product by strided column broadcast and free-axis reduction."""
    rows, inner = left.shape[::-1] if transpose else left.shape
    assert inner == right.shape[0]
    result = cx.temp(rows, right.shape[1])
    scratch = cx.temp(rows, inner)
    pitch = cx.shapes[left.slot][-1]
    strides = (1, pitch) if transpose else (pitch, 1)
    matrix = _chol._pattern(cx, left, rows, inner, *strides)
    for col in range(right.shape[1]):
        vector = _chol._pattern(cx, right.cols(col), rows, inner, 0, cx.shapes[right.slot][-1])
        _chol._binary(cx, 'broadcast_mul', _chol._pattern(cx, scratch, rows, inner, inner, 1), matrix, vector)
        cx.issue('sum_cols', result.cols(col), scratch)
    cx.release(scratch)
    return result


def _references(cx, laplacian, fixed_voltage):
    size = laplacian.shape[0]
    free = cx.binary('le', fixed_voltage, 0.)
    fixed = cx.binary('le', free, 0.)
    reference = cx.binary('copy', fixed_voltage)
    infinity = cx.binary('fill', fixed_voltage, float('inf'))
    cx.issue('copy_if', reference, infinity, free)
    cx.release(infinity)
    adjacent = cx.binary('lt', laplacian, 0.)
    for node in range(size):
        diagonal = adjacent.rows(node, 1).cols(node)
        cx.issue('fill', diagonal, diagonal, 1.)
    neighbors = cx.temp(size, size)
    for _ in range(size - 1):
        cx.issue('fill', neighbors, neighbors, float('inf'))
        row = _as_row(cx, reference)
        for node in range(size):
            cx.issue('copy_if', neighbors.rows(node, 1), row, adjacent.rows(node, 1))
        cx.release(row)
        cx.issue('min_cols', reference, neighbors)
    cx.release(neighbors)
    cx.release(adjacent)
    connected = cx.binary('lt', reference, float('inf'))
    cx.issue('mul', free, free, connected)
    base = cx.select(connected, reference, 0.)
    cx.release(reference)
    return connected, fixed, free, base


def _as_row(cx, vector):
    row = cx.temp(1, vector.shape[0])
    for node in range(vector.shape[0]):
        cx.issue('copy', row.cols(node), vector.rows(node, 1))
    return row


def _response(cx, incidence, conductance, fixed_voltage, drives):
    weighted = _scale_rows(cx, incidence, conductance)
    matrix = _product(cx, incidence, weighted, transpose=True)
    cx.release(weighted)
    connected, fixed, free, base = _references(cx, matrix, fixed_voltage)
    offset = cx.binary('sub', fixed_voltage, base)
    cx.issue('mul', offset, offset, fixed)
    boundary = _product(cx, matrix, offset)
    size = matrix.shape[0]
    rhs = cx.temp(size, 1 + drives.shape[0])
    cx.issue('neg', rhs.cols(0), boundary)
    cx.release(boundary)
    for axis in range(drives.shape[0]):
        for node in range(size):
            cx.issue('copy', rhs.rows(node, 1).cols(axis + 1), drives.rows(axis, 1).cols(node))
    solution = _scale_rows(cx, rhs, free)
    cx.release(rhs)
    lower = _scale_rows(cx, matrix, free)
    cx.release(matrix)
    free_row = _as_row(cx, free)
    cx.issue('mul_rows', lower, lower, free_row)
    cx.release(free_row)
    pinned = cx.binary('le', free, 0.)
    cx.release(free)
    for node in range(size):
        diagonal = lower.rows(node, 1).cols(node)
        cx.issue('add', diagonal, diagonal, pinned.rows(node, 1))
    cx.release(pinned)
    inverse, failed = _chol.emit_factor(cx, lower)
    _chol.emit_solve(cx, lower, inverse, solution)
    cx.release(inverse)
    cx.release(failed)
    cx.release(lower)
    cx.issue('add', offset, offset, solution.cols(0))
    return connected, fixed, base, offset, solution


def _sweep(cx, drives, connected, voltage, response, emf, winding, limit, iterations):
    live = _product(cx, drives, connected)
    target = _product(cx, drives, voltage)
    cx.issue('sub', target, target, emf)
    coupling = _product(cx, drives, response)
    count = drives.shape[0]
    denominator = cx.binary('copy', winding)
    for axis in range(count):
        entry = denominator.rows(axis, 1)
        cx.issue('add', entry, entry, coupling.rows(axis, 1).cols(axis))
    inverse = emit_recip(cx, denominator, seed=_vector_recip, steps=0)
    cx.release(denominator)
    minimum = cx.binary('neg', limit)
    amps = cx.temp(count, 1)
    cx.issue('fill', amps, amps, 0.)
    for _ in range(iterations):
        for axis in range(count):
            row = coupling.rows(axis, 1)
            dest = amps.rows(axis, 1)
            other = _product(cx, row, amps)
            own = cx.binary('mul', row.cols(axis), dest)
            cx.issue('sub', other, other, own)
            cx.release(own)
            cx.issue('sub', other, target.rows(axis, 1), other)
            cx.issue('mul', other, other, inverse.rows(axis, 1))
            for bound, left, right in ((minimum, minimum.rows(axis, 1), other), (limit, other, limit.rows(axis, 1))):
                outside = cx.binary('greater', left, right)
                cx.issue('copy_if', other, bound.rows(axis, 1), outside)
                cx.release(outside)
            cx.issue('copy_if', dest, other, live.rows(axis, 1))
            cx.release(other)
    for tile in (live, target, coupling, inverse, minimum):
        cx.release(tile)
    return amps


def emit(cx, nnode, iterations, source_node, source_voltage, line_nodes, line_resistance, actuator_node,
         back_emf, actuator_resistance, current_limit, line_enabled):
    sources = _indicators(cx, source_node, nnode)
    drives = _indicators(cx, actuator_node, nnode)
    incidence = _indicators(cx, line_nodes.cols(0), nnode)
    end = _indicators(cx, line_nodes.cols(1), nnode)
    cx.issue('sub', incidence, incidence, end)
    cx.release(end)
    reciprocal = emit_recip(cx, line_resistance, seed=_vector_recip, steps=0)
    conductance = cx.select(line_enabled, reciprocal, 0.)
    cx.release(reciprocal)
    fixed_voltage = _product(cx, sources, source_voltage, transpose=True)
    connected, fixed, base, offset, solution = _response(cx, incidence, conductance, fixed_voltage, drives)
    response = solution.cols(1, drives.shape[0])
    nodes = cx.binary('add', base, offset)
    cx.issue('copy_if', nodes, fixed_voltage, fixed)
    amps = _sweep(cx, drives, connected, nodes, response, back_emf, actuator_resistance, current_limit, iterations)
    drop = _product(cx, response, amps)
    cx.issue('sub', offset, offset, drop)
    cx.issue('add', nodes, base, offset)
    cx.issue('copy_if', nodes, fixed_voltage, fixed)
    terminal = _product(cx, drives, nodes)
    flow = _product(cx, incidence, offset)
    cx.issue('mul', flow, flow, conductance)
    loss = cx.binary('mul', flow, flow)
    cx.issue('mul', loss, loss, line_resistance)
    balance = _product(cx, incidence, flow, transpose=True)
    loads = _product(cx, drives, amps, transpose=True)
    cx.issue('add', balance, balance, loads)
    supply = _product(cx, sources, balance)
    power = cx.binary('mul', source_voltage, supply)
    negative = cx.binary('lt', power, 0.)
    returned = cx.binary('neg', power)
    regen = cx.select(negative, returned, 0.)
    flags = cx.temp(nnode, 1, nl.int32)
    cx.issue('copy', flags, connected)
    for tile in (sources, drives, incidence, conductance, fixed_voltage, connected, fixed, base, offset, solution,
                 drop, balance, loads, negative, returned):
        cx.release(tile)
    return flags, nodes, terminal, amps, cx.binary('mul', terminal, amps), flow, loss, supply, power, regen


def build(m=None, G=1, *, nnode, nsource, nline, nactuator, iterations=8):
    dimensions = (nnode, nsource, nline, nactuator, iterations)
    if any(type(value) is not int or value < 1 for value in dimensions) or nsource > nnode:
        raise ValueError('expected positive circuit dimensions and distinct source nodes')
    if m is not None:
        return m.cache((__name__, G, *dimensions), lambda: build(G=G, nnode=nnode, nsource=nsource, nline=nline,
                                                                 nactuator=nactuator, iterations=iterations))
    cx = _conv.Context(G)
    inputs = (cx.temp(nsource, 1, nl.int32), cx.temp(nsource, 1), cx.temp(nline, 2, nl.int32), cx.temp(nline, 1),
              cx.temp(nactuator, 1, nl.int32), *(cx.temp(nactuator, 1) for _ in range(3)), cx.temp(nline, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, nnode, iterations, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def kernel(source_node, source_voltage, line_nodes, line_resistance, actuator_node, back_emf,
               actuator_resistance, current_limit, line_enabled):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((source_node, source_voltage, line_nodes, line_resistance, actuator_node,
                                       back_emf, actuator_resistance, current_limit, line_enabled)):
            nisa.dma_copy(dst=slots[index], src=field)
        _chol.execute_ops(slots, ops)
        results = []
        for index in outputs:
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            results.append(out)
        return tuple(results)

    types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(inputs)])
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], types)
