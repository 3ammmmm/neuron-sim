"""Moving FEM chambers: consistent wall heat, gas work and updated pressure loads."""

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.loads.cloth_pressure import kernel as cloth_pressure
from neuron_sim.fem.loads.fem_cavity_pressure import kernel as fem_cavity_pressure
from neuron_sim.runtime.conv import gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.fem.thermal.fem_chamber_heat.static import BINDING

FemChamberHeat = namedtuple('FemChamberHeat', BINDING.writes)


def _divide(cx, numerator, denominator):
    return emit_div(cx, numerator, denominator, seed=cloth_pressure._reciprocal, steps=0)


def _positive(cx, value):
    zero = cx.binary('fill', value, 0.)
    mask = cx.binary('greater', value, zero)
    cx.release(zero)
    fem_cavity_pressure._require_finite(cx, mask, value)
    return mask


def _geometry(cx, mesh, position, previous, active):
    enabled = cx.temp(len(mesh.faces), 1)
    cx.issue('fill', enabled, enabled, 1.)
    intact, vector, terms = cloth_pressure._geometry(cx, mesh, position, enabled)
    cx.release(enabled)
    cx.issue('scale', vector, vector, .5)
    squared = emit_dot3(cx, vector, vector)
    usable = _positive(cx, squared)
    cx.issue('mul', intact, intact, usable)
    safe = cx.select(intact, squared, 1.)
    inverse = emit_rsqrt(cx, safe)
    cx.issue('mul', safe, safe, inverse)
    area = cx.select(intact, safe, 0.)
    _release(cx, squared, usable, safe, inverse)

    complete = cx.binary('fill', previous, 1.)
    for index, group in enumerate(mesh.chamber):
        flag = complete.rows(group, 1)
        cx.issue('mul', flag, flag, intact.rows(index, 1))
    cx.release(intact)
    total = cx.binary('fill', previous, 0.)
    cx.issue('scale', terms, terms, .5)
    scatter_add_static(cx, total, mesh.chamber, terms)
    cx.release(terms)
    fem_cavity_pressure._require_finite(cx, complete, total)
    cx.issue('scale', total, total, 1 / 3)
    volume = cx.select(complete, total, 0.)
    _release(cx, complete, total)
    valid = _positive(cx, volume)
    prior = _positive(cx, previous)
    activity = cx.binary('copy', active)
    cx.issue('mul', valid, valid, prior)
    cx.issue('mul', valid, valid, activity)
    _release(cx, prior, activity)
    return volume, area, vector, valid


def _exchange(cx, mesh, wall, gas, area, face_valid, coefficient, dt, insulated):
    scale = cx.select(face_valid, coefficient, 0.)
    zero = cx.binary('fill', scale, 0.)
    cx.issue('copy_if', scale, zero, insulated)
    cx.release(zero)
    cx.issue('mul', scale, scale, area)
    cx.issue('mul_rows', scale, scale, dt)
    cx.issue('scale', scale, scale, 1 / 12)
    initial = gather_static(cx, gas, mesh.chamber)
    local = []
    for indices in zip(*mesh.faces, strict=True):
        delta = gather_static(cx, wall, indices)
        cx.issue('sub', delta, initial, delta)
        local.append(delta)
    cx.release(initial)
    total = cx.binary('add', local[0], local[1])
    cx.issue('add', total, total, local[2])
    for delta in local:
        cx.issue('add', delta, delta, total)
        cx.issue('mul', delta, delta, scale)
    _release(cx, total, scale)
    face = cx.binary('add', local[0], local[1])
    cx.issue('add', face, face, local[2])
    nodal = cx.binary('fill', wall, 0.)
    for index, vertices in enumerate(mesh.faces):
        for vertex, delta in zip(vertices, local, strict=True):
            target = nodal.rows(vertex, 1)
            cx.issue('add', target, target, delta.rows(index, 1))
    _release(cx, *local)
    heat = cx.binary('fill', gas, 0.)
    for index, group in enumerate(mesh.chamber):
        target = heat.rows(group, 1)
        cx.issue('sub', target, target, face.rows(index, 1))
    return face, nodal, heat


def _gas(cx, volume, previous, valid, energy, heat, capacity, gamma, outside):
    prior = cx.select(valid, previous, 1.)
    current = cx.select(valid, volume, 1.)
    factor = cx.select(valid, gamma, 1.)
    cx.issue('offset', factor, factor, -1.)
    numerator = cx.binary('mul', factor, energy)
    work = _divide(cx, numerator, prior)
    cx.issue('sub', prior, current, prior)
    cx.issue('mul', work, work, prior)
    _release(cx, numerator, prior)
    updated = cx.binary('add', energy, heat)
    cx.issue('sub', updated, updated, work)
    cx.issue('mul', factor, factor, updated)
    absolute = _divide(cx, factor, current)
    temperature = _divide(cx, updated, capacity)
    pressure = cx.select(valid, absolute, 0.)
    cx.issue('sub', absolute, absolute, outside)
    difference = cx.select(valid, absolute, 0.)
    gas = cx.select(valid, temperature, 0.)
    _release(cx, current, factor, absolute, temperature)
    return work, updated, gas, pressure, difference


def emit(cx, mesh, position, temperature, capacity, previous_volume, internal_energy, gas_capacity,
         gamma, external_pressure, coefficient, dt, fixed, insulated, active):
    bits = cx.temp(*active.shape, nl.int32)
    if not mesh.faces:
        cx.issue('fill', bits, bits, 0.)
        def zero(tile):
            return cx.binary('fill', tile, 0.)

        return (zero(previous_volume), zero(coefficient), bits, zero(coefficient), zero(temperature),
                zero(temperature), cx.binary('copy', temperature), zero(previous_volume), zero(previous_volume),
                cx.binary('copy', internal_energy), zero(previous_volume), zero(previous_volume),
                zero(previous_volume), zero(position.rows(0, 1)), zero(position))
    volume, area, vector, valid = _geometry(cx, mesh, position, previous_volume, active)
    cx.issue('copy', bits, valid)
    face_valid = gather_static(cx, valid, mesh.chamber)
    initial = _divide(cx, internal_energy, gas_capacity)
    face, nodal, heat = _exchange(cx, mesh, temperature, initial, area, face_valid, coefficient, dt, insulated)
    cx.release(initial)
    support = cx.select(fixed, nodal, 0.)
    safe = cx.binary('fill', capacity, 1.)
    free = cx.binary('abs', nodal)
    zero = cx.binary('fill', free, 0.)
    cx.issue('greater', free, free, zero)
    cx.issue('copy_if', free, zero, fixed)
    cx.issue('copy_if', safe, capacity, free)
    change = _divide(cx, nodal, safe)
    cx.issue('add', change, temperature, change)
    wall = cx.select(free, change, temperature)
    _release(cx, safe, free, zero, change)
    gas = _gas(cx, volume, previous_volume, valid, internal_energy, heat, gas_capacity, gamma, external_pressure)
    load = gather_static(cx, gas[-1], mesh.chamber)
    force = fem_cavity_pressure._masked_vectors(cx, vector, face_valid)
    _release(cx, vector, face_valid, valid)
    for axis in range(3):
        column = force.cols(axis)
        cx.issue('mul', column, column, load)
    cx.release(load)
    share = cx.binary('scale', force, 1 / 3)
    nodes = cx.binary('fill', position, 0.)
    for index, vertices in enumerate(mesh.faces):
        for vertex in vertices:
            target = nodes.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(index, 1))
    cx.release(share)
    return volume, area, bits, face, nodal, support, wall, heat, *gas, force, nodes


@dataclass(kw_only=True)
class ChamberKernel(_conv.Kernel):
    mesh: cloth_pressure.Topology

    def inputs(self, position, temperature, capacity, previous_volume, internal_energy, gas_capacity,
               gamma, external_pressure, coefficient, dt, fixed=False, insulated=False, active=True):
        count = len(position)
        nodes = (count, self.mesh.nvertex)
        faces = (count, len(self.mesh.faces))
        groups = (count, len(self.mesh.anchors))
        if position.shape != (*nodes, 3) or temperature.shape != nodes:
            raise ValueError('expected position (env,node,3) and temperature (env,node)')
        if position.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 position and temperature')
        values = (position, temperature, capacity, previous_volume, internal_energy, gas_capacity, gamma,
                  external_pressure, coefficient, dt, fixed, insulated, active)
        shapes = (position.shape, nodes, nodes, groups, groups, groups, groups, groups, faces, (count,),
                  nodes, faces, groups)
        fields = {}
        for name, value, shape, dtype in zip(self.reads, values, shapes, self.dtypes, strict=True):
            field = np.broadcast_to(value, shape)
            if dtype == np.int32:
                if field.dtype != bool:
                    raise TypeError('expected boolean masks')
            else:
                field = field.astype(np.float32, copy=False)
                if name not in ('position', 'previous_volume') and not np.isfinite(field).all():
                    raise ValueError('expected finite thermal and gas fields')
            fields[name] = field
        if (fields['capacity'][~fields['fixed']] <= 0).any() or (fields['gas_capacity'] <= 0).any():
            raise ValueError('expected positive free and gas capacities')
        nonnegative = ('coefficient', 'dt', 'internal_energy', 'external_pressure')
        if (fields['gamma'] <= 1).any() or any((fields[name] < 0).any() for name in nonnegative):
            raise ValueError('expected gamma > 1 and nonnegative energy, pressure, coefficient and dt')
        for name, field in fields.items():
            if field.ndim > 1 and field.shape[1] == 0:
                fields[name] = np.zeros((count, 1, *field.shape[2:]), field.dtype)
        return SimpleNamespace(nenv=count, **fields)

    def unpack(self, count, batches):
        nodes, faces, groups = self.mesh.nvertex, len(self.mesh.faces), len(self.mesh.anchors)
        sizes = (groups, faces, groups, faces, nodes, nodes, nodes, groups, groups, groups, groups, groups,
                 groups, faces, nodes)
        outputs = []
        for name, size, tiles in zip(self.writes, sizes, zip(*batches, strict=True), strict=True):
            width = tiles[0].shape[-1]
            value = np.concatenate(tiles).reshape(-1, tiles[0].shape[2], width)[:count, :size]
            if width == 1:
                value = value[..., 0]
            if name == 'valid':
                if value.dtype != np.int32 or not ((value == 0) | (value == 1)).all():
                    raise ValueError('invalid validity bits')
                value = value.astype(bool)
            outputs.append(value)
        result = FemChamberHeat(*outputs)
        if (result.internal_energy < 0).any():
            raise ValueError('negative updated gas energy; reduce heat or volume step')
        return result

    def run(self, *args, **kwargs):
        data = self.inputs(*args, **kwargs)
        return self.unpack(data.nenv, (self.simulate_batch(*ports) for ports in self.batches(data)))


def build(faces, cavity, nnode, G=1):
    mesh = fem_cavity_pressure.bind(faces, cavity, nnode)
    cx = _conv.Context(G)
    nodes, count, groups = max(1, nnode), max(1, len(mesh.faces)), max(1, len(mesh.anchors))
    inputs = (cx.temp(nodes, 3), cx.temp(nodes, 1), cx.temp(nodes, 1), *(cx.temp(groups, 1) for _ in range(5)),
              cx.temp(count, 1), cx.temp(1, 1), cx.temp(nodes, 1, nl.int32), cx.temp(count, 1, nl.int32),
              cx.temp(groups, 1, nl.int32))
    indices = tuple(tile.slot for tile in emit(cx, mesh, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(position, temperature, capacity, previous_volume, internal_energy, gas_capacity, gamma,
               external_pressure, coefficient, dt, fixed, insulated, active):
        slots = [nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.sbuf) for idx in range(len(shapes))]
        ports = (position, temperature, capacity, previous_volume, internal_energy, gas_capacity, gamma,
                 external_pressure, coefficient, dt, fixed, insulated, active)
        for idx in range(len(ports)):
            nisa.dma_copy(dst=slots[idx], src=ports[idx])
        _conv.execute_ops(slots, ops)
        outputs = []
        for idx in indices:
            result = nl.ndarray(shapes[idx], dtype=dtypes[idx], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[idx])
            outputs.append(result)
        return tuple(outputs)

    return ChamberKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:len(inputs)], (np.float32,) * 10 + (np.int32,) * 3, mesh=mesh)


def run(position, faces, cavity, temperature, capacity, previous_volume, internal_energy, gas_capacity,
        gamma, external_pressure, coefficient, dt, fixed=False, insulated=False, active=True, *, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env,node,3)')
    return build(faces, cavity, position.shape[1], G).run(position, temperature, capacity, previous_volume,
                                                         internal_energy, gas_capacity, gamma, external_pressure,
                                                         coefficient, dt, fixed, insulated, active)


fem_chamber_heat = run
