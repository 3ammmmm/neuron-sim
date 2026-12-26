"""Follower pressure and analytic tangent on a static oriented triangle mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.vector_math.kernel import emit_cross, emit_scale_add
from neuron_sim.types import Binding


class FemPressureTangent(NamedTuple):
    area_vector: np.ndarray
    delta_area_vector: np.ndarray
    external_force: np.ndarray
    action: np.ndarray


BINDING = Binding('fem_pressure_tangent', ('position', 'direction', 'pressure', 'delta_pressure'),
                  FemPressureTangent._fields)


def _edges(cx, faces, field):
    first, second = cx.temp(len(faces), 3), cx.temp(len(faces), 3)
    for row, (base, head, tail) in enumerate(faces):
        origin = field.rows(base, 1)
        cx.issue('sub', first.rows(row, 1), field.rows(head, 1), origin)
        cx.issue('sub', second.rows(row, 1), field.rows(tail, 1), origin)
    return first, second


def _assemble(cx, faces, nodes, load):
    result = cx.temp(nodes, 3)
    cx.issue('fill', result, result, 0.)
    cx.issue('scale', load, load, -1. / 3.)
    for row, indices in enumerate(faces):
        for node in indices:
            target = result.rows(node, 1)
            cx.issue('add', target, target, load.rows(row, 1))
    cx.release(load)
    return result


def emit(cx, faces, position, direction, pressure, delta_pressure):
    """Borrow four input tiles; return two face and two assembled node tiles."""
    first, second = _edges(cx, faces, position)
    delta_first, delta_second = _edges(cx, faces, direction)
    area = emit_cross(cx, first, second)
    change = emit_cross(cx, delta_first, second)
    cx.release(delta_first)
    cx.release(second)
    other = emit_cross(cx, first, delta_second)
    cx.issue('add', change, change, other)
    for tile in (first, delta_second, other):
        cx.release(tile)
    cx.issue('scale', area, area, 0.5)
    cx.issue('scale', change, change, 0.5)

    load, geometric = cx.temp(len(faces), 3), cx.temp(len(faces), 3)
    for axis in range(3):
        cx.issue('mul', load.cols(axis), pressure, area.cols(axis))
        cx.issue('mul', geometric.cols(axis), pressure, change.cols(axis))
    tangent = emit_scale_add(cx, geometric, delta_pressure, area)
    cx.release(geometric)
    nodes = position.shape[0]
    return area, change, _assemble(cx, faces, nodes, load), _assemble(cx, faces, nodes, tangent)


class PressureKernel(Kernel):
    def run(self, position, direction, pressure, delta_pressure=0):
        """Simulate one frame, broadcasting pressures and discarding batch padding."""
        if position.shape[1:] != self.shapes[0][2:] or direction.shape != position.shape:
            raise ValueError('expected matching position and direction (env, node, 3)')
        if position.dtype != np.float32 or direction.dtype != np.float32:
            raise TypeError('expected float32 position and direction')
        shape = (len(position), self.shapes[2][2])
        data = SimpleNamespace(nenv=len(position), position=position, direction=direction,
                               pressure=np.broadcast_to(np.asarray(pressure, np.float32), shape),
                               delta_pressure=np.broadcast_to(np.asarray(delta_pressure, np.float32), shape))
        area = np.empty((*shape, 3), np.float32)
        outputs = FemPressureTangent(area, np.empty_like(area), np.zeros_like(position), np.zeros_like(position))
        if not area.size:
            return outputs
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for target, result in zip(outputs, self.simulate_batch(*args), strict=True):
                chunk = target[batch * width:(batch + 1) * width]
                chunk[:] = result.reshape(width, -1, 3)[:len(chunk)]
        return outputs


def build(faces, nnode, G=1):
    """Specialize only to connectivity, node count (including isolated nodes) and G."""
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    topology = faces.tolist()
    if any(not 0 <= node < nnode for face in topology for node in face):
        raise IndexError('face node index out of bounds')
    cx = Context(G)
    inputs = (cx.temp(nnode, 3), cx.temp(nnode, 3), cx.temp(len(faces), 1), cx.temp(len(faces), 1))
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, direction, pressure, delta_pressure):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((position, direction, pressure, delta_pressure)):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return PressureKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:4])


def fem_pressure_tangent(faces, position, direction, pressure, delta_pressure=0, *, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env, node, 3)')
    return build(faces, position.shape[1], G).run(position, direction, pressure, delta_pressure)
