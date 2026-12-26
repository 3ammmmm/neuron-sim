"""Simultaneous heat exchange across a static cloth/cable junction map."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import prim_recip
from neuron_sim.types import Binding, make_data_class


class ThermalSide(NamedTuple):
    point_temperature: np.ndarray
    point_heat_rate: np.ndarray
    node_heat_rate: np.ndarray
    temperature: np.ndarray


class ClothCableHeat(NamedTuple):
    cloth: ThermalSide
    cable: ThermalSide


class Model(NamedTuple):
    bindings: np.ndarray
    ncloth: int
    ncable: int


BINDING = Binding(
    'cloth_cable_heat',
    ('cloth_temperature', 'cable_temperature', 'weights', 'coordinate', 'length', 'conductivity',
     'cloth_capacity', 'cable_capacity', 'dt', 'active'),
    tuple(f'{side}_{field}' for side in ClothCableHeat._fields for field in ThermalSide._fields),
)
_Data = make_data_class(tuple(dict.fromkeys(BINDING.reads + BINDING.writes)))


def _interpolate(cx, side, nodes, basis):
    state = cx.fields[side + '_temperature']
    point = cx.temp(len(nodes), 1)
    for column, weight in enumerate(basis):
        term = _conv.gather_static(cx, state, nodes[:, column])
        if column == 0:
            cx.issue('mul', point, term, weight)
        else:
            cx.issue('mul', term, term, weight)
            cx.issue('add', point, point, term)
        cx.release(term)
    result = cx.select(cx.fields['active'], point, 0.)
    cx.release(point)
    cx.fields[side + '_point_temperature'] = result
    return result


def _advance(cx, side, nodes, basis, rate):
    state = cx.fields[side + '_temperature']
    total = cx.binary('fill', state, 0.)
    cx.fields[side + '_node_heat_rate'] = total
    if len(nodes):
        cx.fields[side + '_point_heat_rate'] = rate
        fluxes = [cx.binary('mul', rate, weight) for weight in basis]
        for link, row in enumerate(nodes):
            for node, flux in zip(row, fluxes, strict=True):
                target = total.rows(int(node), 1)
                cx.issue('add', target, target, flux.rows(link, 1))
        for flux in fluxes:
            cx.release(flux)
    else:
        return

    energy = cx.binary('mul_rows', total, cx.fields['dt'])
    delta = prim_recip.emit_div(cx, energy, cx.fields[side + '_capacity'])
    cx.release(energy)
    cx.issue('add', delta, state, delta)
    stopped = cx.binary('le', cx.fields['dt'], 0.)
    running = cx.binary('lt', stopped, 1.)
    cx.release(stopped)
    changed = cx.binary('mul_rows', total, running)
    cx.release(running)
    cx.issue('mask_bits', changed, changed, 0x7fffffff)
    cx.fields[side + '_temperature'] = cx.select(changed, delta, state)
    cx.release(changed)
    cx.release(delta)


def emit(cx, model):
    """Read both old states before replacing either temperature field."""
    nodes = np.asarray(model.bindings)
    if not len(nodes):
        for side in ClothCableHeat._fields:
            _advance(cx, side, nodes, (), None)
        return
    limits = (model.ncloth,) * 3 + (model.ncable,) * 2
    nodes = np.asarray([[int(node) if 0 <= node < limit else 0 for node, limit in zip(row, limits, strict=True)]
                        for row in nodes])
    active = cx.fields['active']
    cloth = [cx.select(active, cx.fields['weights'].cols(col), 0.) for col in range(3)]
    end = cx.select(active, cx.fields['coordinate'], 0.)
    start = cx.binary('fill', end, 1.)
    cx.issue('sub', start, start, end)
    cable = (start, end)
    faces, edges = nodes[:, :3], nodes[:, 3:]
    surface = _interpolate(cx, 'cloth', faces, cloth)
    wire = _interpolate(cx, 'cable', edges, cable)
    difference = cx.binary('sub', wire, surface)
    gain = cx.binary('mul', cx.fields['length'], cx.fields['conductivity'])
    cx.issue('mul', gain, gain, difference)
    cx.release(difference)
    incoming = cx.select(active, gain, 0.)
    cx.issue('neg', gain, gain)
    outgoing = cx.select(active, gain, 0.)
    cx.release(gain)
    _advance(cx, 'cloth', faces, cloth, incoming)
    _advance(cx, 'cable', edges, cable, outgoing)
    for weight in (*cloth, *cable):
        cx.release(weight)


def build(m, G=1):
    bindings = np.asarray(m.bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 5 or bindings.dtype.kind not in 'iu':
        raise ValueError('expected integer (link, 5) bindings')
    count = len(bindings)
    cx = _conv.Context(G)
    sizes = (m.ncloth, m.ncable, count, count, count, count, m.ncloth, m.ncable, 1, count)
    reads = BINDING.reads if count else BINDING.reads[:2]
    for name, rows in zip(reads, sizes[:len(reads)], strict=True):
        cx.fields[name] = cx.temp(rows, 3 if name == 'weights' else 1, nl.int32 if name == 'active' else nl.float32)
    emit(cx, m)
    writes = tuple(name for name in BINDING.writes if name in cx.fields)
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
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(cloth_temperature, cable_temperature, weights, coordinate, length, conductivity,
               cloth_capacity, cable_capacity, dt, active):
        return launch((cloth_temperature, cable_temperature, weights, coordinate, length, conductivity,
                       cloth_capacity, cable_capacity, dt, active))

    @nki.jit
    def empty(cloth_temperature, cable_temperature):
        return launch((cloth_temperature, cable_temperature))

    types = tuple(np.int32 if name == 'active' else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if count else empty, shapes[:len(reads)], types, reads, writes)


def prepare(cloth_temperature, cable_temperature, bindings, weights, coordinate, length, conductivity,
            cloth_capacity, cable_capacity, dt, *, active=True):
    """Broadcast frame inputs without inspecting which junctions are enabled."""
    if cloth_temperature.dtype != np.float32 or cable_temperature.dtype != np.float32:
        raise TypeError('expected float32 temperatures')
    nenv, ncloth = cloth_temperature.shape
    if cable_temperature.ndim != 2 or cable_temperature.shape[0] != nenv:
        raise ValueError('expected matching temperature environment counts')
    model = Model(np.asarray(bindings), ncloth, cable_temperature.shape[1])
    shape = (nenv, len(bindings))
    mask = np.broadcast_to(active, shape)
    if mask.dtype != np.bool_:
        raise TypeError('expected boolean active mask')

    def field(value, target=shape):
        return np.broadcast_to(np.asarray(value, np.float32), target)

    data = _Data(nenv, np.dtype(np.float32), cloth_temperature, cable_temperature, field(weights, (*shape, 3)),
                 field(coordinate), field(length), field(conductivity), field(cloth_capacity, cloth_temperature.shape),
                 field(cable_capacity, cable_temperature.shape), field(dt, (nenv, 1)), mask,
                 np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty_like(cloth_temperature),
                 np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty_like(cable_temperature))
    return model, data


def run(*args, **kwargs):
    model, data = prepare(*args, **kwargs)
    result = build(model).simulate(data)
    return ClothCableHeat(*(ThermalSide(*(getattr(result, side + '_' + field) for field in ThermalSide._fields))
                            for side in ClothCableHeat._fields))
