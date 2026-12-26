"""Runtime hydrostatic line integration on a static directed cable graph."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core import cable_node_force
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.types import Binding, make_data_class


class CableBuoyancy(NamedTuple):
    submerged_interval: np.ndarray
    displaced_volume: np.ndarray
    center_of_buoyancy: np.ndarray
    edge_force: np.ndarray
    node_force: np.ndarray
    support_reaction: np.ndarray


BINDING = Binding('cable_buoyancy', ('position', 'water_level', 'gravity', 'density', 'area', 'fixed'),
                  CableBuoyancy._fields)
_CableData = make_data_class(BINDING.reads + BINDING.writes)


def _interval(cx, first, last, valid):
    count = first.shape[0]
    one = cx.binary('fill', valid, 1.)
    level = cx.binary('mul_rows', one, cx.fields['water_level'])
    left = cx.binary('sub', level, first.cols(2))
    right = cx.binary('sub', level, last.cols(2))
    cx.release(level)
    zero = cx.binary('fill', valid, 0.)
    wet_left = cx.binary('greater', left, zero)
    wet_right = cx.binary('greater', right, zero)
    crossing = cx.binary('sub', wet_left, wet_right)
    cx.issue('abs', crossing, crossing)
    depth = cx.select(wet_left, left, right)
    cx.issue('sub', left, left, right)
    cx.release(right)
    cx.issue('abs', left, left)
    span = cx.select(crossing, left, 1.)
    cx.release(left)
    ratio = emit_div(cx, depth, span)
    interior = cx.binary('greater', span, depth)
    partial = cx.select(interior, ratio, one)
    for tile in (span, depth, ratio, interior):
        cx.release(tile)
    fraction = cx.binary('mul', wet_left, wet_right)
    cx.issue('copy_if', fraction, partial, crossing)
    cx.release(partial)
    cx.issue('mul', fraction, fraction, valid)
    active = cx.binary('greater', fraction, zero)
    cx.release(zero)
    interval = cx.temp(count, 2)
    cx.issue('mul', crossing, crossing, wet_right)
    cx.issue('sub', interval.cols(0), one, fraction)
    cx.issue('mul', interval.cols(0), interval.cols(0), crossing)
    cx.issue('copy', interval.cols(1), fraction)
    cx.issue('copy_if', interval.cols(1), one, wet_right)
    cx.issue('mul', interval.cols(1), interval.cols(1), active)
    cx.release(crossing)
    cx.fields['submerged_interval'] = interval
    half = cx.binary('scale', fraction, .5)
    cx.issue('sub', one, one, half)
    weights = tuple(cx.select(wet, one, half) for wet in (wet_left, wet_right))
    for tile in (one, half, wet_left, wet_right):
        cx.release(tile)
    return fraction, active, weights


def _integrate(cx, edges):
    fields = cx.fields
    first, last = (_conv.gather_static(cx, fields['position'], ids) for ids in zip(*edges, strict=True))
    delta = cx.binary('sub', last, first)
    undo = _rescale(cx, delta)
    length, valid = _normalize(cx, delta, 0.)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    cx.release(delta)
    fraction, active, weights = _interval(cx, first, last, valid)
    cx.release(valid)
    cx.issue('mul', length, length, fraction)
    cx.issue('mul', length, length, fields['area'])
    cx.release(fraction)
    fields['displaced_volume'] = length
    mass = cx.binary('mul_rows', length, fields['density'])
    cx.issue('neg', mass, mass)
    force = cx.temp(len(edges), 3)
    center = cx.binary('fill', force, 0.)
    for axis in range(3):
        cx.issue('mul_rows', force.cols(axis), mass, fields['gravity'].cols(axis))
        for point, weight in zip((first, last), weights, strict=True):
            cx.issue('mul', point.cols(axis), point.cols(axis), weight)
        cx.issue('add', first.cols(axis), first.cols(axis), last.cols(axis))
        cx.issue('copy_if', center.cols(axis), first.cols(axis), active)
        for point, weight in zip((first, last), weights, strict=True):
            cx.issue('mul', point.cols(axis), force.cols(axis), weight)
    for tile in (mass, *weights):
        cx.release(tile)
    fields.update(center_of_buoyancy=center, edge_force=force)
    return dict(force_start=first, force_end=last, edge_valid=active)


def emit(cx, edges, nnode):
    fields = cx.fields
    loads = _integrate(cx, edges) if edges else {}
    cx.fields = loads
    cable_node_force.emit(cx, edges, nnode)
    cx.fields = fields
    fields['node_force'] = loads.pop('node_force')
    for tile in loads.values():
        cx.release(tile)
    reaction = cx.binary('fill', fields['node_force'], 0.)
    for axis in range(3):
        opposite = cx.binary('neg', fields['node_force'].cols(axis))
        cx.issue('copy_if', reaction.cols(axis), opposite, fields['fixed'])
        cx.release(opposite)
    fields['support_reaction'] = reaction


def build(edges, nnode, G=1):
    """Specialize connectivity only; all fluid and cable fields remain dynamic."""
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError('expected integer edges of shape (nedge, 2)')
    edges = tuple((int(start), int(end)) for start, end in edges)
    if nnode < 0 or any(not 0 <= node < nnode for pair in edges for node in pair):
        raise ValueError('node index out of range')
    cx = _conv.Context(G)
    if edges:
        cx.fields.update(position=cx.temp(nnode, 3), water_level=cx.temp(1, 1), gravity=cx.temp(1, 3),
                         density=cx.temp(1, 1), area=cx.temp(len(edges), 1))
    if nnode:
        cx.fields['fixed'] = cx.temp(nnode, 1, nl.int32)
    inputs = tuple(cx.fields)
    if nnode:
        emit(cx, edges, nnode)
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
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, water_level, gravity, density, area, fixed):
        return launch((position, water_level, gravity, density, area, fixed))

    @nki.jit
    def isolated(fixed):
        return launch((fixed,))

    @nki.jit
    def empty():
        return launch(())

    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in inputs)
    function = kernel if edges else (isolated if nnode else empty)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        function, shapes[:len(inputs)], types, inputs, writes)


def prepare(position, nedge, water_level, gravity, density, area, fixed=False):
    """Broadcast host inputs and allocate logical output shapes for a reusable build."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions of shape (nenv, nnode, 3)')
    nenv, nnode = position.shape[:2]
    fixed = np.broadcast_to(fixed, (nenv, nnode))
    if fixed.dtype != np.bool_:
        raise ValueError('expected a boolean fixed mask')

    def field(value, *tail):
        array = np.broadcast_to(np.asarray(value, np.float32), (nenv, *tail))
        if not np.isfinite(array).all():
            raise ValueError('expected finite fluid and cable parameters')
        return array

    density, area = field(density), field(area, nedge)
    if any(value < 0 for array in (density, area) for value in array.flat):
        raise ValueError('density and area must be nonnegative')
    shape = (nenv, nedge)
    return _CableData(nenv, position.dtype, position, field(water_level), field(gravity, 3), density, area, fixed,
                      np.empty((*shape, 2), np.float32), np.empty(shape, np.float32), np.empty((*shape, 3), np.float32),
                      np.empty((*shape, 3), np.float32), np.empty_like(position), np.empty_like(position))


def run(position, edges, water_level, gravity, density, area, fixed=False):
    data = prepare(position, len(edges), water_level, gravity, density, area, fixed)
    kernel = build(edges, position.shape[1])
    result = kernel.simulate(data) if position.size else data
    return CableBuoyancy(*(getattr(result, name) for name in BINDING.writes))
