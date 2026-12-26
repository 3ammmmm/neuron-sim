"""Current-area flux integration and a single thermal constraint commit per node."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static, scatter_static
from neuron_sim.primitives.vector_math.kernel import emit_cross
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.types import Binding


class FemThermalBoundary(NamedTuple):
    face_power: np.ndarray
    surface_power: np.ndarray
    nodal_power: np.ndarray
    temperature: np.ndarray
    reaction_heat: np.ndarray
    unabsorbed_heat: np.ndarray
    boundary_heat: np.ndarray


BINDING = Binding('fem_thermal_boundary', (
    'position', 'heat_flux', 'conduction_power', 'nodal_capacity', 'temperature', 'fixed', 'target_temperature', 'dt',
), FemThermalBoundary._fields)


def _exterior(tets, faces, nnode):
    for indices, width in ((tets, 4), (faces, 3)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer indices with {width} columns')
        if (indices < 0).any() or (indices >= nnode).any():
            raise IndexError('node index out of bounds')
    incidence = Counter()
    for tet in tets.tolist():
        if len(set(tet)) != 4:
            raise ValueError('tetrahedron requires four distinct nodes')
        incidence.update(combinations(sorted(tet), 3))
    selected = {}
    for index, nodes in enumerate(faces.tolist()):
        key = tuple(sorted(nodes))
        if not incidence[key]:
            raise ValueError('declared face is not a tetrahedron face')
        if incidence[key] == 1:
            if key in selected:
                raise ValueError('duplicate boundary face')
            selected[key] = index
    return list(selected.values())


def _surface(cx, position, flux, faces, selected):
    face = cx.binary('fill', flux, 0.)
    surface = cx.binary('fill', position.cols(0), 0.)
    if selected:
        nodes = faces[selected].tolist()
        first, second, third = (gather_static(cx, position, column) for column in zip(*nodes, strict=True))
        cx.issue('sub', second, second, first)
        cx.issue('sub', third, third, first)
        cx.release(first)
        cross = emit_cross(cx, second, third)
        cx.release(second)
        cx.release(third)
        unit, area = emit_normalize3(cx, cross)
        cx.release(cross)
        cx.release(unit)
        cx.issue('scale', area, area, 0.5)
        power = gather_static(cx, flux, selected)
        cx.issue('mul', power, power, area)
        cx.release(area)
        scatter_static(cx, face, selected, power)
        cx.issue('scale', power, power, 1 / 3)
        for index, triangle in enumerate(nodes):
            for node in triangle:
                dest = surface.rows(node, 1)
                cx.issue('add', dest, dest, power.rows(index, 1))
        cx.release(power)
    return face, surface


def _sum(cx, values):
    total = cx.binary('copy', values.rows(0, 1))
    for row in range(1, values.shape[0]):
        cx.issue('add', total, total, values.rows(row, 1))
    return total


def emit(cx, faces, selected, position, flux, conduction, capacity, temperature, fixed, target, step):
    face, surface = _surface(cx, position, flux, faces, selected)
    nodal = cx.binary('add', conduction, surface)
    heat = cx.binary('mul_rows', nodal, step)
    zero = cx.binary('le', capacity, 0.)
    ones = cx.binary('fill', capacity, 1.)
    safe = cx.select(zero, ones, capacity)
    updated = emit_div(cx, heat, safe)
    cx.release(safe)
    cx.issue('add', updated, temperature, updated)
    cx.issue('mul_rows', ones, ones, step)
    cx.issue('le', ones, ones, 0.)
    cx.issue('copy_if', updated, temperature, ones)
    cx.issue('copy_if', updated, temperature, zero)
    cx.release(ones)
    cx.issue('copy_if', updated, target, fixed)
    stored = cx.binary('sub', updated, temperature)
    cx.issue('mul', stored, capacity, stored)
    cx.issue('sub', stored, stored, heat)
    reaction = cx.select(fixed, stored, 0.)
    cx.release(stored)
    unabsorbed = cx.select(zero, heat, 0.)
    cx.issue('fill', zero, zero, 0.)
    cx.issue('copy_if', unabsorbed, zero, fixed)
    cx.release(zero)
    cx.release(heat)
    boundary = _sum(cx, face)
    cx.issue('mul', boundary, boundary, step)
    total = _sum(cx, reaction)
    cx.issue('add', boundary, boundary, total)
    cx.release(total)
    return face, surface, nodal, updated, reaction, unabsorbed, boundary


@dataclass(kw_only=True)
class ThermalKernel(Kernel):
    nnode: int
    nface: int

    def run(self, position, heat_flux, conduction_power, nodal_capacity, temperature, fixed, target_temperature, dt,
            *, launch=None):
        """Broadcast and pack dynamic fields; launch defaults to the NKI simulator."""
        shape = position.shape[:2]
        if position.shape != (len(position), self.nnode, 3) or temperature.shape != shape:
            raise ValueError('expected position (env, node, 3) and temperature (env, node)')
        if position.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 position and temperature')
        nenv = len(position)
        fixed = np.broadcast_to(fixed, shape)
        if fixed.dtype != np.bool_:
            raise TypeError('expected boolean fixed mask')

        def field(value, size=shape):
            return np.broadcast_to(np.asarray(value, np.float32), size)

        flux = field(heat_flux, (nenv, self.nface))
        conduction, capacity, target = map(field, (conduction_power, nodal_capacity, target_temperature))
        step = field(dt, (nenv,))
        inputs = position, flux, conduction, capacity, temperature, target[fixed], step
        if not all(np.isfinite(value).all() for value in inputs):
            raise ValueError('expected finite thermal inputs')
        if (capacity < 0).any() or (step < 0).any():
            raise ValueError('expected nonnegative nodal capacity and dt')
        result = FemThermalBoundary(np.empty_like(flux), *(np.empty_like(temperature) for _ in range(5)),
                                    np.empty_like(step))
        if not self.nnode:
            position = np.zeros((nenv, 1, 3), np.float32)
            conduction = capacity = temperature = target = np.zeros((nenv, 1), np.float32)
            fixed = np.zeros((nenv, 1), bool)
        data = SimpleNamespace(nenv=nenv, position=position, heat_flux=flux if self.nface else np.zeros((nenv, 1)),
                               conduction_power=conduction, nodal_capacity=capacity, temperature=temperature,
                               fixed=fixed, target_temperature=target, dt=step)
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            outputs = self.simulate_batch(*args) if launch is None else launch(*args)
            for dest, source in zip(result, outputs, strict=True):
                if dest.size:
                    chunk = dest[batch * width:(batch + 1) * width]
                    chunk[:] = source.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(tets, faces, nnode, G=1):
    """Specialize only mesh connectivity and batch width; allow isolated nodes."""
    selected = _exterior(tets, faces, nnode)
    cx = Context(G)
    rows = max(1, nnode)
    inputs = (cx.temp(rows, 3), cx.temp(max(1, len(faces)), 1), cx.temp(rows, 1), cx.temp(rows, 1),
              cx.temp(rows, 1), cx.temp(rows, 1, nl.int32), cx.temp(rows, 1), cx.temp(1, 1))
    outputs = tuple(tile.slot for tile in emit(cx, faces, selected, *inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, heat_flux, conduction_power, nodal_capacity, temperature, fixed, target_temperature, dt):
        args = (position, heat_flux, conduction_power, nodal_capacity, temperature, fixed, target_temperature, dt)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return ThermalKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                         kernel, shapes[:8], (np.float32,) * 5 + (np.int32, np.float32, np.float32),
                         nnode=nnode, nface=len(faces))


def fem_thermal_boundary(tets, faces, position, heat_flux, conduction_power, nodal_capacity, temperature, fixed,
                         target_temperature, dt, *, G=1):
    return build(tets, faces, position.shape[1], G).run(
        position, heat_flux, conduction_power, nodal_capacity, temperature, fixed, target_temperature, dt,
    )
