"""Resident explicit thermal diffusion on a static cable graph."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_bending_geometry.kernel import _normalize, _rescale
from neuron_sim.cable.core.cable_node_force import _runs
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding, make_data_class


class CableHeat(NamedTuple):
    temperature: np.ndarray
    node_capacity: np.ndarray
    node_source: np.ndarray
    conduction: np.ndarray
    surface_loss: np.ndarray
    fixed_flux: np.ndarray
    fixed_heat: np.ndarray
    edge_temperature: np.ndarray
    edge_heat: np.ndarray
    net_heat: np.ndarray


_MATERIAL = ('area', 'conductivity', 'heat_capacity', 'transfer', 'ambient', 'edge_source', 'perimeter')
BINDING = Binding('cable_heat', ('position', 'temperature', 'local_source', 'dt', 'fixed', *_MATERIAL),
                  (*CableHeat._fields, 'edge_valid', 'active'))
_Data = make_data_class(BINDING.reads + BINDING.writes[1:])


def _assemble(cx, ends, values):
    total = cx.temp(*cx.fields['temperature'].shape)
    cx.issue('fill', total, total, 0.)
    for first, count, left, right in _runs(tuple(zip(*ends, strict=True))):
        sides = ((left, values[0]), (right, values[1]))
        for node, field in (sides if left >= right else sides[::-1]):
            row = total.rows(node, count)
            cx.issue('add', row, row, field.rows(first, count))
    return total


def _geometry(cx, ends):
    fields = cx.fields
    origin, delta = (_conv.gather_static(cx, fields['position'], indices) for indices in ends)
    cx.issue('sub', delta, delta, origin)
    cx.release(origin)
    undo = _rescale(cx, delta)
    length, valid = _normalize(cx, delta, 0.)
    cx.release(delta)
    cx.issue('mul', length, length, undo)
    cx.release(undo)
    fields['edge_valid'] = cx.temp(*valid.shape, nl.int32)
    cx.issue('copy', fields['edge_valid'], valid)
    inverse = emit_recip_or(cx, length, valid, 0.)
    cx.release(valid)
    axial = cx.binary('mul', fields['conductivity'], fields['area'])
    cx.issue('mul', axial, axial, inverse)
    cx.release(inverse)

    squared = cx.binary('scale', fields['area'], np.pi)
    empty = cx.binary('le', squared, 0.)
    one = cx.binary('fill', squared, 1.)
    safe = cx.select(empty, one, squared)
    cx.release(empty)
    cx.release(one)
    circular = emit_rsqrt(cx, safe)
    cx.release(safe)
    cx.issue('mul', circular, circular, squared)
    cx.release(squared)
    cx.issue('scale', circular, circular, 2.)
    default = cx.binary('lt', fields['perimeter'], 0.)
    perimeter = cx.select(default, circular, fields['perimeter'])
    cx.release(default)
    cx.release(circular)
    cooling = cx.binary('mul', fields['transfer'], perimeter)
    cx.release(perimeter)
    cx.issue('mul', cooling, cooling, length)
    cx.issue('scale', cooling, cooling, .5)
    volume = cx.binary('mul', fields['area'], length)
    cx.release(length)
    capacity = cx.binary('mul', volume, fields['heat_capacity'])
    half = cx.binary('scale', capacity, .5)
    fields['node_capacity'] = _assemble(cx, ends, (half, half))
    cx.issue('mul', half, volume, fields['edge_source'])
    cx.release(volume)
    cx.issue('scale', half, half, .5)
    source = _assemble(cx, ends, (half, half))
    cx.release(half)
    cx.issue('add', source, source, fields['local_source'])
    fields['node_source'] = source
    return axial, cooling, capacity


def _power(cx, ends, current, axial, cooling):
    fields = cx.fields
    left, right = (_conv.gather_static(cx, current, indices) for indices in ends)
    flow = fields['conduction']
    cx.issue('sub', flow.cols(0), right, left)
    cx.issue('mul', flow.cols(0), flow.cols(0), axial)
    cx.issue('neg', flow.cols(1), flow.cols(0))
    for temp in (left, right):
        cx.issue('sub', temp, temp, fields['ambient'])
        cx.issue('mul', temp, temp, cooling)
    cx.issue('add', fields['surface_loss'], left, right)
    cx.issue('sub', left, flow.cols(0), left)
    cx.issue('sub', right, flow.cols(1), right)
    power = _assemble(cx, ends, (left, right))
    cx.release(left)
    cx.release(right)
    cx.issue('add', power, power, fields['node_source'])
    return power


def _mean(cx, ends, values):
    left, right = (_conv.gather_static(cx, values, indices) for indices in ends)
    cx.issue('add', left, left, right)
    cx.release(right)
    cx.issue('scale', left, left, .5)
    return left


def emit(cx, ends, substeps):
    """Keep the initial state intact and commit only after gathering both ends."""
    fields = cx.fields
    if not ends[0]:
        fields['temperature'] = cx.binary('copy', fields['temperature'])
        fields['node_source'] = cx.binary('copy', fields['local_source'])
        fields['node_capacity'] = cx.binary('fill', fields['temperature'], 0.)
        fields['active'] = cx.temp(*fields['temperature'].shape, nl.int32)
        cx.issue('fill', fields['active'], fields['active'], 0)
        flux = cx.binary('neg', fields['local_source'])
        fields['fixed_flux'] = cx.select(fields['fixed'], flux, 0.)
        cx.release(flux)
        step = cx.binary('scale', fields['dt'], 1. / substeps)
        cx.issue('mul', step, step, fields['fixed_flux'])
        heat = cx.binary('fill', step, 0.)
        for _ in range(substeps):
            cx.issue('add', heat, heat, step)
        cx.release(step)
        fields['fixed_heat'] = heat
        fields['net_heat'] = cx.temp(1, 1)
        cx.issue('fill', fields['net_heat'], fields['net_heat'], 0.)
        return
    axial, cooling, capacity = _geometry(cx, ends)
    initial = fields['temperature']
    current = cx.binary('copy', initial)
    step = cx.binary('scale', fields['dt'], 1. / substeps)
    free = cx.binary('lt', fields['fixed'], 1.)
    empty = cx.binary('le', fields['node_capacity'], 0.)
    zero = cx.binary('fill', initial, 0.)
    active = cx.select(empty, zero, free)
    cx.release(free)
    cx.release(empty)
    fields['active'] = cx.temp(*initial.shape, nl.int32)
    cx.issue('copy', fields['active'], active)
    inverse = emit_recip_or(cx, fields['node_capacity'], active, 0.)
    fields['conduction'] = cx.temp(len(ends[0]), 2)
    fields['surface_loss'] = cx.temp(*axial.shape)
    flux = cx.temp(*initial.shape)
    heat = cx.binary('copy', zero)
    work = cx.temp(*initial.shape)
    for _ in range(substeps):
        power = _power(cx, ends, current, axial, cooling)
        cx.issue('neg', work, power)
        cx.issue('copy', flux, zero)
        cx.issue('copy_if', flux, work, fields['fixed'])
        cx.issue('mul', work, step, flux)
        cx.issue('add', heat, heat, work)
        cx.issue('mul', work, step, power)
        cx.release(power)
        cx.issue('mul', work, work, inverse)
        cx.issue('add', work, current, work)
        cx.issue('copy_if', current, work, active)
    for tile in (zero, axial, cooling, step, active, inverse):
        cx.release(tile)
    fields.update(temperature=current, fixed_flux=flux, fixed_heat=heat)
    fields['edge_temperature'] = _mean(cx, ends, current)
    cx.issue('sub', work, current, initial)
    change = _mean(cx, ends, work)
    cx.release(work)
    cx.issue('mul', change, change, capacity)
    cx.release(capacity)
    net = cx.temp(1, 1)
    cx.issue('fill', net, net, 0.)
    for edge in range(change.shape[0]):
        cx.issue('add', net, net, change.rows(edge, 1))
    fields.update(edge_heat=change, net_heat=net)


def build(nnode, edges, substeps=1, G=1):
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected an integer endpoint table')
    if (edges < 0).any() or (edges >= nnode).any():
        raise ValueError('node index out of range')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    cx = _conv.Context(G)
    reads = BINDING.reads if len(edges) else ('temperature', 'local_source', 'dt', 'fixed')
    for name in reads:
        rows = len(edges) if name in _MATERIAL else nnode
        cx.fields[name] = cx.temp(rows, 3 if name == 'position' else 1, nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, tuple(tuple(map(int, column)) for column in edges.T), int(substeps))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def connected(position, temperature, local_source, dt, fixed, area, conductivity, heat_capacity, transfer,
                  ambient, edge_source, perimeter):
        return launch((position, temperature, local_source, dt, fixed, area, conductivity, heat_capacity, transfer,
                       ambient, edge_source, perimeter))

    @nki.jit
    def isolated(temperature, local_source, dt, fixed):
        return launch((temperature, local_source, dt, fixed))

    kernel = connected if len(edges) else isolated
    types = tuple(np.int32 if name == 'fixed' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(types)], types, reads, writes)


def pack(position, edges, temperature, area, conductivity, heat_capacity, dt, substeps=1,
         transfer=0, ambient=0, edge_source=0, node_source=0, fixed=False, perimeter=None):
    """Pack a frame; -1 denotes circular perimeter, computed on device."""
    if position.ndim != 3 or position.shape[-1] != 3 or position.dtype != np.float32:
        raise ValueError('expected float32 positions (nenv, nnode, 3)')
    nodes = position.shape[:2]
    segments = (nodes[0], len(edges))
    fixed = np.broadcast_to(fixed, nodes)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')

    def field(value, shape=segments, positive=False):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (positive and (array < 0).any()):
            raise ValueError('expected finite fields and nonnegative materials and dt')
        return array

    materials = [field(value, positive=True) for value in (area, conductivity, heat_capacity, transfer)]
    boundary = field(-1) if perimeter is None else field(perimeter, positive=True)
    materials.extend((field(ambient), field(edge_source), boundary))
    return _Data(nodes[0], position.dtype, position, field(temperature, nodes), field(node_source, nodes),
                 np.broadcast_to(field(dt, (), True), nodes), fixed, *materials,
                 np.empty(nodes, np.float32), np.empty(nodes, np.float32), np.empty((*segments, 2), np.float32),
                 np.empty(segments, np.float32), np.empty(nodes, np.float32), np.empty(nodes, np.float32),
                 np.empty(segments, np.float32), np.empty(segments, np.float32), np.empty(nodes[0], np.float32),
                 np.empty(segments, bool), np.empty(nodes, bool))


def run(position, edges, temperature, area, conductivity, heat_capacity, dt, substeps=1,
        transfer=0, ambient=0, edge_source=0, node_source=0, fixed=False, perimeter=None):
    data = pack(position, edges, temperature, area, conductivity, heat_capacity, dt, substeps,
                transfer, ambient, edge_source, node_source, fixed, perimeter)
    result = build(position.shape[1], edges, substeps).simulate(data)
    return CableHeat(*(getattr(result, name) for name in CableHeat._fields))
