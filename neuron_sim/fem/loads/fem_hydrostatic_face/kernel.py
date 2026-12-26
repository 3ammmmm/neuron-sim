"""Hydrostatic pressure on a static topology with runtime geometry and liquid plane."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, Tile, execute_ops, gather_static, scatter_add_static
from neuron_sim.primitives.vector_math.kernel import _scale, emit_cross, emit_dot3
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.types import Binding


class FemHydrostaticFace(NamedTuple):
    wet_area: np.ndarray
    pressure_center: np.ndarray
    external_force: np.ndarray
    total_force: np.ndarray
    total_moment: np.ndarray
    reaction_force: np.ndarray
    reaction_moment: np.ndarray


BINDING = Binding('fem_hydrostatic_face', ('position', 'plane_point', 'plane_normal', 'density', 'gravity'),
                  FemHydrostaticFace._fields)


def _integrate(cx, depth):
    """Rotate to wet A following dry C. Integrate A-R-P and B-Q-P, R on AB, P on AC, Q on BC."""
    op = cx.binary
    zero = op('fill', depth[0], 0.)
    one = op('fill', depth[0], 1.)
    turn = [op('mul', op('greater', depth[idx], zero), op('le', depth[idx - 1], 0.)) for idx in (1, 2)]

    def rotate(values, step):
        return [cx.select(turn[0], values[(idx + step) % 3],
                          cx.select(turn[1], values[(idx - step) % 3], values[idx])) for idx in range(3)]

    first, middle, last = rotate(depth, 1)
    wet = op('greater', first, zero)
    first = cx.select(wet, first, 0.)
    mid_wet = op('greater', middle, zero)
    second = cx.select(mid_wet, middle, 0.)
    third = cx.select(op('greater', last, zero), last, 0.)

    def edge(start, end, active):
        inverse = emit_recip_or(cx, op('sub', start, end), active, 0.)
        return cx.select(active, op('mul', start, inverse), one), op('mul', op('neg', end), inverse)

    along_ab, at_a_ab = edge(first, middle, op('mul', wet, op('lt', middle, 0.)))
    along_ac, at_a_ac = edge(first, last, op('mul', wet, op('lt', last, 0.)))
    along_bc, at_b_bc = edge(second, last, op('mul', mid_wet, op('lt', last, 0.)))
    main = op('mul', wet, op('mul', along_ab, along_ac))
    extra = op('mul', at_a_ac, cx.select(mid_wet, along_bc, 0.))
    height = op('add', op('add', first, second), third)
    weight_r = op('add', height, second)
    weight_p = op('add', height, third)
    weight_a = op('add', op('add', height, first),
                  op('add', op('mul', at_a_ab, weight_r), op('mul', at_a_ac, weight_p)))
    primary = (weight_a, op('mul', along_ab, weight_r), op('mul', along_ac, weight_p))
    secondary = (at_a_ac, op('offset', at_b_bc, 2.), op('add', along_ac, along_bc))
    extra_load = op('mul', extra, second)
    loads = [op('scale', op('add', op('mul', main, base), op('mul', extra_load, tail)), 1. / 12.)
             for base, tail in zip(primary, secondary, strict=True)]
    return op('add', main, extra), rotate(loads, -1)


def _sum_nodes(cx, vectors):
    result = cx.binary('copy', vectors.rows(0, 1))
    for node in range(1, vectors.shape[0]):
        cx.issue('add', result, result, vectors.rows(node, 1))
    return result


def emit(cx, faces, position, plane_point, plane_normal, density, gravity):
    """Borrow frame tiles and return seven resident outputs in binding order."""
    borrowed = set(range(len(cx.shapes))) - cx.free

    def retain(*tiles):
        for slot in set(range(len(cx.shapes))) - borrowed - cx.free - {tile.slot for tile in tiles}:
            rows, width = cx.shapes[slot][2:]
            cx.release(Tile(slot, 0, rows, 0, width))

    op = cx.binary
    inverse = emit_rsqrt(cx, emit_dot3(cx, plane_normal, plane_normal))
    delta = cx.temp(*position.shape)
    for node in range(position.shape[0]):
        cx.issue('sub', delta.rows(node, 1), plane_point, position.rows(node, 1))
    products = op('mul_rows', delta, plane_normal)
    depth = op('add', products.cols(0), products.cols(1))
    cx.issue('add', depth, depth, products.cols(2))
    cx.issue('mul_rows', depth, depth, inverse)
    retain(depth)
    fraction, weights = _integrate(cx, [gather_static(cx, depth, indices) for indices in faces.T])
    retain(fraction, *weights)
    vertices = [gather_static(cx, position, indices) for indices in faces.T]
    edges = [op('sub', vertex, vertices[0]) for vertex in vertices[1:]]
    area_vector = op('scale', emit_cross(cx, *edges), .5)
    square = emit_dot3(cx, area_vector, area_vector)
    valid = op('greater', square, op('fill', square, 0.))
    area = op('mul', square, emit_rsqrt(cx, cx.select(valid, square, 1.)))
    wet_area = op('mul', area, fraction)
    pressure = op('mul', density, gravity)
    loads = [op('mul_rows', cx.select(valid, weight, 0.), pressure) for weight in weights]
    total = op('add', op('add', loads[0], loads[1]), loads[2])
    norm = emit_recip_or(cx, total, op('greater', total, op('fill', total, 0.)), 0.)
    center = op('fill', area_vector, 0.)
    external = op('fill', position, 0.)
    inward = op('neg', area_vector)
    for indices, vertex, load in zip(faces.T, vertices, loads, strict=True):
        cx.issue('add', center, center, _scale(cx, op('mul', load, norm), vertex))
        scatter_add_static(cx, external, indices, _scale(cx, load, inward))
    force = _sum_nodes(cx, external)
    moment = _sum_nodes(cx, emit_cross(cx, position, external))
    outputs = wet_area, center, external, force, moment, op('neg', force), op('neg', moment)
    retain(*outputs)
    return outputs


class HydroKernel(Kernel):
    def frame(self, position, plane_point, plane_normal, density, gravity):
        if position.ndim != 3 or position.shape[1:] != self.output_shapes[2]:
            raise ValueError('expected position (env, node, 3)')
        if position.dtype != np.float32:
            raise TypeError('expected float32 position')
        count = len(position)
        point, normal, rho, accel = [np.broadcast_to(np.asarray(value, np.float32), shape) for value, shape in (
            (plane_point, (count, 3)), (plane_normal, (count, 3)), (density, (count,)), (gravity, (count,)))]
        if not all(np.isfinite(field).all() for field in (position, point, normal, rho, accel)):
            raise ValueError('expected finite inputs')
        if (~normal.any(axis=1)).any() or (rho < 0).any() or (accel < 0).any():
            raise ValueError('expected nonzero normal and nonnegative density and gravity')
        if position.shape[1] == 0:
            position = np.zeros((count, 1, 3), np.float32)
        return SimpleNamespace(nenv=count, position=position, plane_point=point, plane_normal=normal,
                               density=rho, gravity=accel)

    def run(self, position, plane_point, plane_normal, density, gravity):
        data = self.frame(position, plane_point, plane_normal, density, gravity)
        width = 128 * self.G
        result = FemHydrostaticFace(*(np.empty((data.nenv, *shape), np.float32) for shape in self.output_shapes))
        for batch, inputs in enumerate(self.batches(data)):
            for field, output in zip(result, self.simulate_batch(*inputs), strict=True):
                chunk = field[batch * width:(batch + 1) * width]
                chunk[:] = output.reshape(width, -1)[:len(chunk), :field[0].size].reshape(chunk.shape)
        return result


def build(faces, nnode, G=1):
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (face, 3)')
    if (faces < 0).any() or (faces >= nnode).any():
        raise IndexError('face node index out of bounds')
    cx = Context(G)
    inputs = [cx.temp(max(nnode, 1), 3), cx.temp(1, 3), cx.temp(1, 3), cx.temp(1, 1), cx.temp(1, 1)]
    topology = faces if len(faces) else np.zeros((1, 3), np.int32)
    outputs = tuple(tile.slot for tile in emit(cx, topology, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(position, plane_point, plane_normal, density, gravity):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((position, plane_point, plane_normal, density, gravity)):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        result = []
        for slot in outputs:
            target = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=target, src=slots[slot])
            result.append(target)
        return tuple(result)

    program = HydroKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                          kernel, shapes[:len(inputs)])
    program.output_shapes = ((len(faces),), (len(faces), 3), (nnode, 3), *((3,),) * 4)
    return program


def fem_hydrostatic_face(faces, position, plane_point, plane_normal, density, gravity, *, G=1):
    if position.ndim != 3:
        raise ValueError('expected position (env, node, 3)')
    return build(faces, position.shape[1], G).run(position, plane_point, plane_normal, density, gravity)
