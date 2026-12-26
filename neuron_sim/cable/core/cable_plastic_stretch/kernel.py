"""Unilateral cable plasticity and directed nodal loads in one NKI launch."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class PlasticStretch(NamedTuple):
    length: np.ndarray
    trial_tension: np.ndarray
    yielded: np.ndarray
    plastic_stretch: np.ndarray
    rest_length: np.ndarray
    elastic_stretch: np.ndarray
    tension: np.ndarray
    force_start: np.ndarray
    force_end: np.ndarray
    node_force: np.ndarray
    no_response: np.ndarray


BINDING = Binding('cable_plastic_stretch', ('position', 'reference_length', 'stiffness', 'yield_tension',
                                            'hardening', 'plastic_stretch', 'valid'), PlasticStretch._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _extension(cx, length, rest, mask):
    difference = cx.binary('sub', length, rest)
    positive = cx.binary('greater', length, rest)
    cx.issue('mul', positive, positive, mask)
    extension = cx.select(positive, difference, 0.)
    cx.release(positive)
    cx.release(difference)
    return extension


def emit(cx, edges):
    fields = cx.fields
    position = fields['position']
    nodes = cx.temp(*position.shape)
    cx.issue('fill', nodes, nodes, 0.)
    fields['node_force'] = nodes
    if not edges:
        return

    starts, ends = zip(*edges, strict=True)
    force = _conv.gather_static(cx, position, ends)
    origin = _conv.gather_static(cx, position, starts)
    cx.issue('sub', force, force, origin)
    cx.release(origin)
    length, defined = _unit_and_length(cx, force)
    stiffness, slope = fields['stiffness'], fields['hardening']
    reference, history = fields['reference_length'], fields['plastic_stretch']
    active = cx.select(fields['valid'], defined, 0.)
    cx.release(defined)
    zero = cx.binary('fill', length, 0.)
    responsive = cx.binary('greater', stiffness, zero)
    cx.issue('mul', active, active, responsive)
    cx.release(responsive)
    inactive = cx.temp(len(edges), 1, nl.int32)
    cx.issue('le', inactive, active, 0.)

    old_rest = cx.binary('add', reference, history)
    trial = _extension(cx, length, old_rest, active)
    cx.release(old_rest)
    cx.issue('mul', trial, trial, stiffness)
    limit = cx.binary('mul', slope, history)
    cx.issue('add', limit, limit, fields['yield_tension'])
    yielded = cx.temp(len(edges), 1, nl.int32)
    cx.issue('greater', yielded, trial, limit)
    excess = cx.binary('sub', trial, limit)
    cx.release(limit)
    modulus = cx.binary('add', stiffness, slope)
    safe = cx.select(yielded, modulus, 1.)
    cx.release(modulus)
    increment = emit_div(cx, excess, safe)
    cx.release(excess)
    cx.release(safe)
    cx.issue('add', increment, increment, history)
    updated = cx.select(yielded, increment, history)
    cx.release(increment)
    rest = cx.binary('add', reference, updated)
    resistance = cx.binary('add', fields['yield_tension'], slope)
    cx.issue('greater', resistance, resistance, zero)
    cx.release(zero)
    cx.issue('mul', active, active, resistance)
    cx.release(resistance)
    elastic = _extension(cx, length, rest, active)
    cx.release(active)
    tension = cx.binary('mul', stiffness, elastic)
    for axis in range(3):
        cx.issue('mul', force.cols(axis), force.cols(axis), tension)
    opposite = cx.binary('neg', force)
    for first, count, left, right in _runs(edges):
        endpoints = ((left, force), (right, opposite))
        for node, source in (endpoints if left >= right else endpoints[::-1]):
            total = nodes.rows(node, count)
            cx.issue('add', total, total, source.rows(first, count))
    fields.update(length=length, trial_tension=trial, yielded=yielded, plastic_stretch=updated,
                  rest_length=rest, elastic_stretch=elastic, tension=tension, force_start=force,
                  force_end=opposite, no_response=inactive)


def build(edges, nnode, G=1):
    """Specialize the static endpoint map, keeping history and materials dynamic."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple((int(start), int(end)) for start, end in edges)
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    reads = BINDING.reads if edges else ()
    writes = BINDING.writes if edges else ('node_force',) if nnode else ()
    if nnode:
        cx.fields['position'] = cx.temp(int(nnode), 3)
        for name in reads[1:]:
            cx.fields[name] = cx.temp(len(edges), 1, nl.int32 if name == 'valid' else nl.float32)
        emit(cx, edges)
    outputs = tuple(cx.fields[name].slot for name in writes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(reads) + len(outputs)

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
    def kernel(position, reference_length, stiffness, yield_tension, hardening, plastic_stretch, valid):
        return launch((position, reference_length, stiffness, yield_tension, hardening, plastic_stretch, valid))

    @nki.jit
    def isolated():
        return launch(())

    types = (np.float32,) * 6 + (np.int32,) if edges else ()
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if edges else isolated, shapes[:len(reads)], types, reads, writes)


def run(position, edges, reference_length, stiffness, yield_tension, hardening, plastic_stretch, valid=True):
    """Simulate one frame. Only plastic_stretch is carried into the next frame."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    kernel = build(edges, position.shape[1])
    shape = (len(position), len(edges))
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise ValueError('expected a boolean validity mask')
    values = [np.broadcast_to(np.asarray(value, np.float32), shape)
              for value in (reference_length, stiffness, yield_tension, hardening, plastic_stretch)]
    if any(not 0 < value < np.inf for value in values[0].flat):
        raise ValueError('reference_length must be finite and positive')
    if any(not 0 <= value < np.inf for array in values[1:] for value in array.flat):
        raise ValueError('expected finite nonnegative materials and history')
    data = _CableData(len(position), position.dtype, position, *values, valid,
                      length=np.empty(shape, np.float32), trial_tension=np.empty(shape, np.float32),
                      yielded=np.empty(shape, bool), rest_length=np.empty(shape, np.float32),
                      elastic_stretch=np.empty(shape, np.float32), tension=np.empty(shape, np.float32),
                      force_start=np.empty((*shape, 3), np.float32), force_end=np.empty((*shape, 3), np.float32),
                      node_force=np.empty_like(position), no_response=np.empty(shape, bool))
    result = kernel.simulate(data) if position.size else data
    return PlasticStretch(*(getattr(result, name) for name in BINDING.writes))
