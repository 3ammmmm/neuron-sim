"""Directed cable endpoint loads reduced in edge order on NKI."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="cable_node_force",
    summary="Directed cable endpoint loads summed per node in edge order by an NKI kernel.",
    reference=(),
    kernel=("build", "NodalForce", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="chip",
    internal=False,
)


class NodalForce(NamedTuple):
    node_force: np.ndarray
    contribution_count: np.ndarray


BINDING = Binding('cable_node_force', ('force_start', 'force_end', 'edge_valid'), NodalForce._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _runs(edges):
    """Group rows only while both endpoint indices advance by one."""
    first = 0
    for stop in range(1, len(edges) + 1):
        left, right = edges[stop - 1]
        if stop == len(edges) or edges[stop] != (left + 1, right + 1):
            yield first, stop - first, *edges[first]
            first = stop


def emit(cx, edges, nnode):
    """Within a run the higher node base supplies the earlier edge at each shared node."""
    force = cx.temp(nnode, 3)
    count = cx.temp(nnode, 1, nl.int32)
    cx.issue('fill', force, force, 0.)
    cx.issue('fill', count, count, 0)
    cx.fields.update(node_force=force, contribution_count=count)
    if not len(edges):
        return

    valid = cx.fields['edge_valid']
    start, end = cx.temp(len(edges), 3), cx.temp(len(edges), 3)
    for masked, name in ((start, 'force_start'), (end, 'force_end')):
        cx.issue('fill', masked, masked, 0.)
        for axis in range(3):
            cx.issue('copy_if', masked.cols(axis), cx.fields[name].cols(axis), valid)

    for first, length, left, right in _runs(edges):
        endpoints = ((left, start), (right, end))
        for node, source in (endpoints if left >= right else endpoints[::-1]):
            total = force.rows(node, length)
            number = count.rows(node, length)
            cx.issue('add', total, total, source.rows(first, length))
            cx.issue('add', number, number, valid.rows(first, length))
    cx.release(start)
    cx.release(end)


def build(edges, nnode, G=1):
    """Specialize the directed endpoint map, never the loads or validity bits."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple((int(left), int(right)) for left, right in edges)
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    inputs = BINDING.reads if len(edges) else ()
    if inputs:
        cx.fields.update(force_start=cx.temp(len(edges), 3), force_end=cx.temp(len(edges), 3),
                         edge_valid=cx.temp(len(edges), 1, nl.int32))
    if nnode:
        emit(cx, edges, int(nnode))
    writes = BINDING.writes if nnode else ()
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
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(force_start, force_end, edge_valid):
        return launch((force_start, force_end, edge_valid))

    @nki.jit
    def isolated():
        return launch(())

    input_types = (np.float32, np.float32, np.int32) if inputs else ()
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if inputs else isolated, shapes[:len(inputs)], input_types, inputs, writes)


def run(edges, force_start, force_end, edge_valid, nnode):
    """Simulate the nodal load sum with float32 forces and a broadcastable boolean mask."""
    if force_start.shape[1:] != (len(edges), 3) or force_end.shape != force_start.shape:
        raise ValueError('expected matching endpoint forces of shape (nenv, nedge, 3)')
    if force_start.dtype != np.float32 or force_end.dtype != force_start.dtype:
        raise ValueError('expected matching float32 forces')
    edge_valid = np.broadcast_to(edge_valid, force_start.shape[:2])
    if edge_valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    kernel = build(edges, nnode)
    shape = (len(force_start), nnode)
    data = _CableData(shape[0], force_start.dtype, force_start, force_end, edge_valid,
                      np.empty((*shape, 3), np.float32), np.empty(shape, np.int32))
    result = kernel.simulate(data)
    return NodalForce(result.node_force, result.contribution_count)
