"""Tension-driven cable creep with static connectivity and runtime history."""

from math import factorial
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.types import Binding, make_data_class


class CableAxialCreep(NamedTuple):
    length: np.ndarray
    trial_tension: np.ndarray
    permanent_extension: np.ndarray
    rest_length: np.ndarray
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray


_MATERIAL = ('reference_length', 'stiffness', 'creep_rate', 'permanent_extension', 'dt')
BINDING = Binding('cable_axial_creep', ('position', *_MATERIAL, 'edge_valid', 'fixed'), CableAxialCreep._fields)
_CableData = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))


def _decay(cx, exponent):
    """Share a Taylor expm1 near zero between the history and tension updates."""
    decay = emit_exp(cx, exponent)
    change = cx.binary('offset', decay, -1.)
    small = cx.binary('ge', exponent, -0.75)
    arg = cx.select(small, exponent, 0.)
    series = cx.binary('scale', arg, 1 / factorial(9))
    for order in range(8, 0, -1):
        cx.issue('offset', series, series, 1 / factorial(order))
        cx.issue('mul', series, series, arg)
    cx.issue('copy_if', change, series, small)
    cx.issue('offset', series, series, 1.)
    cx.issue('copy_if', decay, series, small)
    for tile in (small, arg, series):
        cx.release(tile)
    return decay, change


def emit(cx, edges, nnode):
    fields = cx.fields
    start, end = zip(*edges, strict=True)
    origin = _conv.gather_static(cx, fields['position'], start)
    force = _conv.gather_static(cx, fields['position'], end)
    cx.issue('sub', force, force, origin)
    cx.release(origin)
    length, defined = _unit_and_length(cx, force)
    cx.release(defined)
    history = fields['permanent_extension']
    rest = cx.binary('add', fields['reference_length'], history)
    gap = cx.binary('sub', length, rest)
    slack = cx.binary('le', gap, 0.)
    stretch = cx.select(fields['edge_valid'], gap, 0.)
    cx.issue('fill', gap, gap, 0.)
    cx.issue('copy_if', stretch, gap, slack)
    cx.release(gap)
    cx.release(slack)
    trial = cx.binary('mul', fields['stiffness'], stretch)
    exponent = cx.binary('mul', fields['stiffness'], fields['creep_rate'])
    cx.issue('mul', exponent, exponent, fields['dt'])
    cx.issue('neg', exponent, exponent)
    decay, change = _decay(cx, exponent)
    cx.release(exponent)
    cx.issue('mul', stretch, stretch, change)
    cx.release(change)
    updated = cx.binary('sub', history, stretch)
    cx.release(stretch)
    cx.issue('add', rest, fields['reference_length'], updated)
    tension = cx.binary('mul', trial, decay)
    cx.release(decay)
    for axis in range(3):
        cx.issue('mul', force.cols(axis), force.cols(axis), tension)
    loads = cx.temp(nnode, 3)
    cx.issue('fill', loads, loads, 0.)
    for first, size, left, right in _runs(edges):
        endpoints = ((left, 'add'), (right, 'sub'))
        for node, op in (endpoints if left >= right else endpoints[::-1]):
            total = loads.rows(node, size)
            cx.issue(op, total, total, force.rows(first, size))
    cx.release(force)
    opposite = cx.binary('neg', loads)
    reaction = cx.temp(nnode, 3)
    cx.issue('fill', reaction, reaction, 0.)
    for axis in range(3):
        cx.issue('copy_if', reaction.cols(axis), opposite.cols(axis), fields['fixed'])
    cx.release(opposite)
    fields.update(length=length, trial_tension=trial, permanent_extension=updated, rest_length=rest,
                  tension=tension, node_force=loads, reaction=reaction)


def build(edges, nnode, G=1):
    """Specialize only the directed graph and physical batch width."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 0 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    edges = tuple((int(left), int(right)) for left, right in edges)
    cx = _conv.Context(G)
    inputs = BINDING.reads if edges else ()
    writes = BINDING.writes if edges else ('node_force', 'reaction') if nnode else ()
    if edges:
        cx.fields['position'] = cx.temp(nnode, 3)
        for name in _MATERIAL:
            cx.fields[name] = cx.temp(len(edges), 1)
        cx.fields['edge_valid'] = cx.temp(len(edges), 1, nl.int32)
        cx.fields['fixed'] = cx.temp(nnode, 1, nl.int32)
        emit(cx, edges, nnode)
    else:
        for name in writes:
            tile = cx.temp(nnode, 3)
            cx.issue('fill', tile, tile, 0.)
            cx.fields[name] = tile
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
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
    def kernel(position, reference_length, stiffness, creep_rate, permanent_extension, dt, edge_valid, fixed):
        return launch((position, reference_length, stiffness, creep_rate, permanent_extension, dt, edge_valid, fixed))

    @nki.jit
    def isolated():
        return launch(())

    types = (np.float32,) * 6 + (np.int32, np.int32) if edges else ()
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if edges else isolated, shapes[:len(inputs)], types, inputs, writes)


def run(position, edges, reference_length, stiffness, creep_rate, permanent_extension, dt,
        edge_valid=True, fixed=False) -> CableAxialCreep:
    """Run one simulated step; only permanent_extension feeds the next step."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    kernel = build(edges, position.shape[1])
    shape = (len(position), len(edges))
    values = (reference_length, stiffness, creep_rate, permanent_extension, dt)
    material = [np.broadcast_to(np.asarray(value, np.float32), shape) for value in values]
    if any(not 0 <= item < np.inf for value in material for item in value.flat) or 0 in material[0]:
        raise ValueError('expected positive reference length and finite nonnegative material, history and dt')
    valid = np.broadcast_to(edge_valid, shape)
    fixed = np.broadcast_to(fixed, position.shape[:2])
    if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean masks')
    data = _CableData(len(position), position.dtype, position, *material, valid, fixed,
                      *(np.empty(shape, np.float32) for _ in range(4)),
                      np.empty_like(position), np.empty_like(position))
    result = kernel.simulate(data)
    return CableAxialCreep(*(getattr(result, name) for name in BINDING.writes))
