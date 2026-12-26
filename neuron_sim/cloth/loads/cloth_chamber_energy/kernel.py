"""Two-frame chamber work, simultaneous transport and two-sided cloth loads."""

from collections import namedtuple
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.cloth.loads.cloth_pressure import kernel as shells
from neuron_sim.runtime.conv import gather_static, scatter_add_static
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.cloth.loads.cloth_chamber_energy.static import BINDING

ClothChamberEnergy = namedtuple('ClothChamberEnergy', BINDING.writes)


class Mesh(NamedTuple):
    shell: shells.Topology
    faces: tuple
    sides: tuple
    openings: tuple
    physical: tuple
    reverse: tuple
    representative: tuple
    exponent: float
    cv: float


def bind(faces, sides, openings, nvertex, count, gas_constant=1, cv=1):
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or len(sides) != len(faces):
        raise ValueError('expected one integer triangle per face pair')
    triangles = tuple(map(tuple, faces.tolist()))
    if count < 1 or len(set(map(frozenset, triangles))) != len(faces):
        raise ValueError('expected chambers and unique physical faces')

    def pairs(values):
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != 2 or values.dtype.kind != 'i':
            raise ValueError('expected signed integer pairs')
        rows = values.tolist()
        if any(start == end or min(start, end) < -1 or max(start, end) >= count for start, end in rows):
            raise ValueError('expected distinct chamber indices or -1')
        return tuple(tuple(count if index == -1 else index for index in pair) for pair in rows)

    sides, openings = pairs(sides), pairs(openings)
    anchors, groups, physical, reverse = [], [], [], []
    representative = [None] * len(faces)
    for group in range(count):
        oriented = []
        for index, pair in enumerate(sides):
            if group in pair:
                flipped = group == pair[1]
                oriented.append(triangles[index][::-1] if flipped else triangles[index])
                representative[index] = len(physical)
                physical.append(index)
                reverse.append(flipped)
                groups.append(group)
        topology = shells.bind(oriented, nvertex)
        if len(topology.anchors) != 1:
            raise ValueError('expected one closed shell per chamber')
        anchors.extend(topology.anchors)
    shell = shells.Topology(nvertex, tuple(triangles[index] for index in physical), tuple(groups), tuple(anchors))
    gas_constant, cv = np.float32(gas_constant), np.float32(cv)
    if not (0 < gas_constant < np.inf and 0 < cv < np.inf):
        raise ValueError('expected positive gas constant and heat capacity')
    return Mesh(shell, triangles, sides, openings, tuple(physical), tuple(reverse), tuple(representative),
                float(gas_constant / cv), float(cv))


def _frame(cx, mesh, position, flags):
    intact, cross, terms = shells._geometry(cx, mesh.shell, position, flags)
    count = len(mesh.shell.anchors)
    closed = cx.temp(count, 1)
    cx.issue('fill', closed, closed, 1.)
    for index, group in enumerate(mesh.shell.chamber):
        flag = closed.rows(group, 1)
        cx.issue('mul', flag, flag, intact.rows(index, 1))
        if mesh.reverse[index]:
            term = terms.rows(index, 1)
            cx.issue('neg', term, term)
    total = cx.binary('fill', closed, 0.)
    scatter_add_static(cx, total, mesh.shell.chamber, terms)
    cx.issue('scale', total, total, 1 / 6)
    volume = cx.select(closed, total, 0.)
    for tile in (intact, terms, closed, total):
        cx.release(tile)
    return volume, cross


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    result = cx.binary('greater', value, zero)
    cx.release(zero)
    return result


def _inverse(cx, value, enabled):
    return emit_recip_or(cx, value, enabled, 0., seed=shells._reciprocal, steps=0)


def _power(cx, ratio, exponent):
    if exponent == 0.5:
        return cx.binary('mul', ratio, emit_rsqrt(cx, ratio))
    if exponent == 1:
        return ratio
    if exponent == 2:
        return cx.binary('mul', ratio, ratio)
    logarithm = cx.temp(*ratio.shape)
    result = cx.temp(*ratio.shape)
    cx.ops.append(('log', logarithm.ref(), ratio.ref(), None))
    cx.issue('scale', logarithm, logarithm, exponent)
    cx.ops.append(('exponential', result.ref(), logarithm.ref(), None))
    cx.instructions['GpSimd'] += 2
    cx.release(logarithm)
    return result


def _extend(cx, field, outside):
    count = field.shape[0]
    extended = cx.temp(count + 1, 1)
    cx.issue('copy', extended.rows(0, count), field)
    cx.issue('copy', extended.rows(count, 1), outside)
    return extended


def _exchange(cx, mesh, gas, heated, initial, valid, occupied, conductance, dt, exterior, temperature):
    op = cx.binary
    first, second = zip(*mesh.openings, strict=True)
    one = op('fill', exterior, 1.)
    pressure = _extend(cx, initial, exterior)
    enabled = _extend(cx, valid, one)
    drive = op('sub', gather_static(cx, pressure, first), gather_static(cx, pressure, second))
    connected = op('mul', gather_static(cx, enabled, first), gather_static(cx, enabled, second))
    demand = cx.select(connected, op('mul', op('mul_rows', conductance, dt), drive), 0.)
    forward = op('ge', demand, 0.)

    def donor(field):
        return cx.select(forward, gather_static(cx, field, first), gather_static(cx, field, second))

    def accumulate(amount, outgoing):
        total = op('fill', pressure, 0.)
        positive = op('abs', amount)
        zero = op('fill', amount, 0.)
        left, right = (first, second) if outgoing else (second, first)
        to_left = cx.select(forward, positive, zero)
        to_right = cx.select(forward, zero, positive)
        for index, (start, end) in enumerate(zip(left, right, strict=True)):
            for target, values in ((start, to_left), (end, to_right)):
                row = total.rows(target, 1)
                cx.issue('add', row, row, values.rows(index, 1))
        return total.rows(0, gas.shape[0])

    total = accumulate(demand, True)
    limited = op('greater', total, gas)
    scale = cx.select(limited, op('mul', gas, _inverse(cx, total, limited)), 1.)
    transfer = op('mul', demand, donor(_extend(cx, scale, one)))
    inverse = _inverse(cx, gas, occupied)
    specific = _extend(cx, op('mul', heated, inverse), op('scale', temperature, mesh.cv))
    transported = op('mul', transfer, donor(specific))
    remaining = cx.select(limited, op('fill', gas, 0.), op('sub', gas, total))
    retained = op('mul', heated, op('mul', remaining, inverse))
    retained = cx.select(_positive(cx, total), retained, heated)
    mass = op('add', remaining, accumulate(transfer, False))
    updated = op('add', retained, accumulate(transported, False))
    flux = op('mul_rows', transfer, _inverse(cx, dt, _positive(cx, dt)))
    return flux, transfer, transported, mass, updated


def emit(cx, mesh, previous_position, position, gas, energy, heat, conductance, dt,
         external_pressure, external_temperature, active):
    op = cx.binary
    flags = gather_static(cx, active, mesh.physical)
    previous, old_cross = _frame(cx, mesh, previous_position, flags)
    cx.release(old_cross)
    volume, cross = _frame(cx, mesh, position, flags)
    area = gather_static(cx, cross, mesh.representative)
    cx.release(cross)
    cx.release(flags)
    valid = op('mul', _positive(cx, previous), _positive(cx, volume))
    inverse = _inverse(cx, volume, valid)
    ratio = op('mul', previous, inverse)
    changed = _positive(cx, op('abs', op('sub', previous, volume)))
    ratio = cx.select(op('mul', valid, changed), ratio, 1.)
    adiabatic = op('mul', energy, _power(cx, ratio, mesh.exponent))
    work = op('sub', energy, adiabatic)
    occupied = _positive(cx, gas)
    heated = op('add', adiabatic, cx.select(op('mul', valid, occupied), heat, 0.))
    initial = op('mul', op('scale', heated, mesh.exponent), inverse)
    if mesh.openings:
        flux, transfer, transported, mass, updated = _exchange(
            cx, mesh, gas, heated, initial, valid, occupied, conductance, dt, external_pressure, external_temperature)
    else:
        flux = transfer = transported = None
        mass, updated = op('copy', gas), heated
    pressure = op('mul', op('scale', updated, mesh.exponent), inverse)
    warm = op('mul', valid, _positive(cx, mass))
    temperature = op('mul', updated, _inverse(cx, op('scale', mass, mesh.cv), warm))
    count = gas.shape[0]
    ambient = gather_static(cx, external_pressure, [0] * count)
    boundary = _extend(cx, cx.select(valid, pressure, ambient), external_pressure)
    minus, plus = zip(*mesh.sides, strict=True)
    jump = op('sub', gather_static(cx, boundary, minus), gather_static(cx, boundary, plus))
    cx.issue('scale', area, area, 0.5)
    for axis in range(3):
        cx.issue('mul', area.cols(axis), area.cols(axis), jump)
    share = op('scale', area, 1 / 3)
    nodes = op('fill', position, 0.)
    for index, vertices in enumerate(mesh.faces):
        for vertex in vertices:
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    bits = cx.temp(count, 1, nl.int32)
    cx.issue('copy', bits, valid)
    return (previous, volume, bits, work, initial, flux, transfer, transported, mass, updated, pressure,
            temperature, area, nodes)


def build(m=None, G=1, *, mesh=None):
    if m is not None:
        if mesh is None:
            mesh = bind(m.faces, m.sides, m.openings, m.nvertex, m.nchamber,
                        getattr(m, 'gas_constant', 1), getattr(m, 'cv', 1))
        return m.cache((__name__, G, mesh), lambda: build(G=G, mesh=mesh))
    cx = conv.Context(G)
    inputs = [cx.temp(mesh.shell.nvertex, 3) for _ in range(2)]
    inputs.extend(cx.temp(len(mesh.shell.anchors), 1) for _ in range(3))
    inputs.append(cx.temp(len(mesh.openings), 1) if mesh.openings else None)
    inputs.extend(cx.temp(1, 1) for _ in range(3))
    inputs.append(cx.temp(len(mesh.faces), 1, nl.int32))
    outputs = emit(cx, mesh, *inputs)
    reads = tuple(name for name, tile in zip(BINDING.reads, inputs, strict=True) if tile is not None)
    writes = tuple(name for name, tile in zip(BINDING.writes, outputs, strict=True) if tile is not None)
    indices = tuple(tile.slot for tile in outputs if tile is not None)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes per partition')
    cx.instructions['DMA'] = len(reads) + len(writes)

    def body(sources):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source)
        for instruction in ops:
            kind, dest, left, right = instruction
            if kind in ('log', 'exponential'):
                nisa.activation(dst=conv._view(slots, dest), data=conv._view(slots, left),
                                op=nl.log if kind == 'log' else nl.exp, engine=nisa.engine.gpsimd)
            else:
                conv.execute_ops(slots, (instruction,))
        results = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(previous_position, position, gas, energy, heat, conductance, dt, external_pressure,
               external_temperature, active):
        return body((previous_position, position, gas, energy, heat, conductance, dt, external_pressure,
                     external_temperature, active))

    @nki.jit
    def sealed(previous_position, position, gas, energy, heat, dt, external_pressure, external_temperature, active):
        return body((previous_position, position, gas, energy, heat, dt, external_pressure,
                     external_temperature, active))

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel if mesh.openings else sealed, shapes[:len(reads)],
                       (np.float32,) * (len(reads) - 1) + (np.int32,), reads, writes)


def cloth_chamber_energy(previous_position, position, faces, sides, gas, energy, heat, openings, conductance, dt,
                         external_pressure=0, external_temperature=1, active=True, *, gas_constant=1, cv=1,
                         G=1, launch=None):
    if position.ndim != 3 or position.shape[-1] != 3 or previous_position.shape != position.shape:
        raise ValueError('expected matching (env, vertex, 3) positions')
    if position.dtype != np.float32 or previous_position.dtype != np.float32:
        raise TypeError('expected float32 positions')
    environments, vertices, _ = position.shape
    count = np.shape(gas)[-1]
    mesh = bind(faces, sides, openings, vertices, count, gas_constant, cv)
    program = build(G=G, mesh=mesh)
    values = locals()
    data = SimpleNamespace(nenv=environments)
    for name, shape in zip(program.input_names, program.shapes, strict=True):
        tail = shape[2:] if shape[-1] == 3 else shape[2:3]
        if name in ('dt', 'external_pressure', 'external_temperature'):
            tail = ()
        setattr(data, name, np.broadcast_to(values[name], (environments, *tail)))
    if data.active.dtype != np.bool_:
        raise TypeError('expected boolean activity')
    result = {}
    for name in program.writes:
        tail = (count,)
        if name in ('flux', 'transfer', 'energy_transfer'):
            tail = (len(openings),)
        elif name in ('face_force', 'node_force'):
            tail = (len(faces) if name == 'face_force' else vertices, 3)
        result[name] = np.empty((environments, *tail), bool if name == 'valid' else np.float32)
    batch = 128 * G
    for index, args in enumerate(program.batches(data)):
        outputs = program.simulate_batch(*args) if launch is None else launch(program, *args)
        for name, tile in zip(program.output_names, outputs, strict=True):
            chunk = result[name][index * batch:(index + 1) * batch]
            chunk[:] = tile.reshape(batch, *chunk.shape[1:])[:len(chunk)]
    return ClothChamberEnergy(**result)
