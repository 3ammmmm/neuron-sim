"""Consistent convection on a static boundary with runtime geometry and thermal state."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_dot3
from neuron_sim.fem.loads.fem_surface_energy.kernel import _interior
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding

BINDING = Binding('fem_surface_convection',
                  ('position', 'temperature', 'capacity', 'ambient', 'coefficient', 'dt', 'fixed', 'insulated'),
                  ('area', 'face_heat', 'nodal_heat', 'environment_heat', 'support_heat', 'temperature'))
FemSurfaceConvection = namedtuple('FemSurfaceConvection', BINDING.writes)


def _area(cx, position, faces):
    origin, along, across = [gather_static(cx, position, ids) for ids in faces.T]
    cx.issue('sub', along, along, origin)
    cx.issue('sub', across, across, origin)
    cx.release(origin)
    normal = emit_cross(cx, along, across)
    cx.release(along)
    cx.release(across)
    square = emit_dot3(cx, normal, normal)
    cx.release(normal)
    zero = cx.binary('fill', square, 0.)
    valid = cx.binary('greater', square, zero)
    cx.release(zero)
    safe = cx.select(valid, square, 1.)
    cx.release(valid)
    inverse = emit_rsqrt(cx, safe)
    cx.release(safe)
    area = cx.binary('mul', square, inverse)
    cx.release(square)
    cx.release(inverse)
    cx.issue('scale', area, area, .5)
    return area


def emit(cx, position, temperature, capacity, ambient, coefficient, dt, fixed, insulated, faces):
    """Borrow inputs and return resident outputs in reference order."""
    area = _area(cx, position, faces)
    zero = cx.binary('fill', coefficient, 0.)
    scale = cx.select(insulated, zero, coefficient)
    cx.release(zero)
    cx.issue('mul', scale, area, scale)
    cx.issue('mul_rows', scale, scale, dt)
    cx.issue('scale', scale, scale, 1 / 12)
    corners = [gather_static(cx, temperature, ids) for ids in faces.T]
    for delta in corners:
        cx.issue('sub', delta, ambient, delta)
    total = cx.binary('add', corners[0], corners[1])
    cx.issue('add', total, total, corners[2])
    for local in corners:
        cx.issue('add', local, total, local)
        cx.issue('mul', local, local, scale)
    cx.release(total)
    cx.release(scale)
    face_heat = cx.binary('add', corners[0], corners[1])
    cx.issue('add', face_heat, face_heat, corners[2])
    environment = cx.binary('fill', dt, 0.)
    nodal = cx.binary('fill', temperature, 0.)
    for index, nodes in enumerate(faces.tolist()):
        cx.issue('add', environment, environment, face_heat.rows(index, 1))
        for node, local in zip(nodes, corners, strict=True):
            target = nodal.rows(node, 1)
            cx.issue('add', target, target, local.rows(index, 1))
    cx.issue('neg', environment, environment)
    for local in corners:
        cx.release(local)
    support = cx.select(fixed, nodal, 0.)
    one = cx.binary('fill', capacity, 1.)
    safe = cx.select(fixed, one, capacity)
    cx.release(one)
    updated = emit_div(cx, nodal, safe)
    cx.release(safe)
    cx.issue('add', updated, temperature, updated)
    magnitude = cx.binary('abs', nodal)
    unchanged = cx.binary('le', magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', updated, temperature, unchanged)
    cx.issue('copy_if', updated, temperature, fixed)
    cx.release(unchanged)
    return FemSurfaceConvection(area, face_heat, nodal, environment, support, updated)


class ConvectionKernel(Kernel):
    def inputs(self, position, temperature, capacity, ambient, coefficient, dt, fixed=False, insulated=False):
        nodes = (len(position), self.shapes[0][2])
        faces = (len(position), self.shapes[3][2])
        if position.shape != (*nodes, 3) or temperature.shape != nodes:
            raise ValueError('expected position (env, node, 3) and temperature (env, node)')
        if position.dtype != np.float32 or temperature.dtype != np.float32:
            raise TypeError('expected float32 position and temperature')
        fixed = np.broadcast_to(fixed, nodes)
        insulated = np.broadcast_to(insulated, faces)
        if fixed.dtype != np.bool_ or insulated.dtype != np.bool_:
            raise TypeError('expected boolean fixed and insulated masks')
        capacity = np.broadcast_to(np.asarray(capacity, np.float32), nodes)
        ambient = np.broadcast_to(np.asarray(ambient, np.float32), faces)
        coefficient = np.broadcast_to(np.asarray(coefficient, np.float32), faces)
        dt = np.broadcast_to(np.asarray(dt, np.float32), (len(position),))
        if (capacity[~fixed] <= 0).any() or (coefficient < 0).any() or (dt < 0).any():
            raise ValueError('require positive free capacity and nonnegative coefficient and dt')
        return SimpleNamespace(nenv=len(position), position=position, temperature=temperature, capacity=capacity,
                               ambient=ambient, coefficient=coefficient, dt=dt, fixed=fixed, insulated=insulated)

    def run(self, position, temperature, capacity, ambient, coefficient, dt, fixed=False, insulated=False):
        data = self.inputs(position, temperature, capacity, ambient, coefficient, dt, fixed, insulated)
        face, node = data.ambient.shape, temperature.shape
        shapes = (face, face, node, data.dt.shape, node, node)
        result = FemSurfaceConvection(*(np.empty(shape, np.float32) for shape in shapes))
        if not data.ambient.size:
            for dest in result[:-1]:
                dest.fill(0)
            result.temperature[:] = temperature
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for dest, src in zip(result, self.simulate_batch(*args), strict=True):
                chunk = dest[batch * width:(batch + 1) * width]
                chunk[:] = src.reshape(width, *dest.shape[1:])[:len(chunk)]
        return result


def build(tets, faces, nnode, G=1):
    """Specialize only the mesh incidence and physical batch width."""
    if _interior(tets, faces, nnode):
        raise ValueError('convection requires exterior faces only')
    cx = Context(G)
    count = len(faces)
    inputs = (cx.temp(nnode, 3), cx.temp(nnode, 1), cx.temp(nnode, 1), cx.temp(count, 1),
              cx.temp(count, 1), cx.temp(1, 1), cx.temp(nnode, 1, nl.int32), cx.temp(count, 1, nl.int32))
    outputs = tuple(tile.slot for tile in emit(cx, *inputs, faces))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, temperature, capacity, ambient, coefficient, dt, fixed, insulated):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (position, temperature, capacity, ambient, coefficient, dt, fixed, insulated)
        for index in range(8):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return ConvectionKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                            kernel, shapes[:8], (np.float32,) * 6 + (np.int32,) * 2)


def fem_surface_convection(tets, faces, position, temperature, capacity, ambient, coefficient, dt,
                           fixed=False, insulated=False, *, G=1):
    return build(tets, faces, position.shape[1], G).run(position, temperature, capacity, ambient, coefficient,
                                                       dt, fixed, insulated)
